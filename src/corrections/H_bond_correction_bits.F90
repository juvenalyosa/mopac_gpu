! Molecular Orbital PACkage (MOPAC)
! Copyright 2021 Virginia Polytechnic Institute and State University
!
! Licensed under the Apache License, Version 2.0 (the "License");
! you may not use this file except in compliance with the License.
! You may obtain a copy of the License at
!
!    http://www.apache.org/licenses/LICENSE-2.0
!
! Unless required by applicable law or agreed to in writing, software
! distributed under the License is distributed on an "AS IS" BASIS,
! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
! See the License for the specific language governing permissions and
! limitations under the License.

logical function connected(atom_i, atom_j, criterion)
!
!   "connected" is true if atom_i and atom_j are within sqrt(criterion) Angstroms
!   of each other, false otherwise.
!
!   if "connected" then:
!
!   If the system is infinite (polymer, layer or solid),
!   then cell_ijk will hold the unit cell translation indices that move atom_j near to
!   atom_i, zero therwise.
!
!   Vab is the position of atom_i relative to atom_j
!
!   Rab is distance from atom_i to atom_j
!
!   if not "connected" then Rab, Vab, and cell_ijk are meaningless.
!
  use molkst_C, only : id, Rab
  use common_arrays_C, only: coord, Vab
  implicit none
  double precision ::  criterion
  integer :: atom_i, atom_j
  double precision, external :: distance
!
  if (id == 0) then
    Vab = coord(:,atom_i) - coord(:,atom_j)
    Rab = Vab(1)**2 + Vab(2)**2 + Vab(3)**2
  else
    Rab = distance(atom_i, atom_j)**2
  end if
  connected = (Rab < criterion)
  if (connected) Rab = sqrt(Rab)
  return
end function connected
subroutine find_XH_bonds(acc, nacc, h_b, nhb)
!
!  Locate all hydrogen atoms involved in O-H and N-H bonds
!  On exit:
!  nhb:   Number of hydrogen atoms involved in O-H or N-H bonds
!  h_b:   Atom numbers of the hydrogen atoms
!
  use molkst_C, only : numat, method_PM7, method_pm6_dh_plus, method_pm6_d3h4, method_pm6_d3h4x, id
  use common_arrays_C, only: nat
  use hbond_neighbours_C, only : hb_nbr_ready, hb_nbr_rcut, hb_nbr_start, hb_nbr_list
  use hb_smooth_C, only : hbs_on, hbs_width
  implicit none
  integer :: nacc, nhb

  integer :: acc(numat), h_b(numat)
  integer :: i, j, is, m
  double precision :: RAH
  logical :: used(numat), use_nbr
  logical, external :: connected
    if (method_pm6_dh_plus) then
      RAH = 1.4d0
      is = 8
    else if (method_PM7) then
      RAH = 1.4d0
      is = 8  ! Change to 16 ASAP
    else if (method_pm6_d3h4 .or. method_pm6_d3h4x) then
      RAH = 1.15d0
      is = 8
    else
      RAH = 1.15d0
      is = 16
    end if
!  HB-SMOOTH (hb_smooth_C): the H bonds up to RAH + hbs_width, weighted by the switch at RAH
    if (hbs_on) RAH = RAH + hbs_width
    used = .false.
    nacc = 0
    nhb  = 0
!
!  With neighbour lists (isolated molecules) only the atoms within hb_nbr_rcut of i
!  are visited, in ascending order of j: same result as the full 1..numat scan.
!
    use_nbr = (id == 0 .and. hb_nbr_ready .and. hb_nbr_rcut >= RAH)
    do i = 1, numat
      if (nat(i) ==  7 .or. nat(i) ==  8 .or. nat(i) ==  is) then
        nacc = nacc + 1
        acc(nacc) = i
        if (use_nbr) then
          do m = hb_nbr_start(i), hb_nbr_start(i + 1) - 1
            j = hb_nbr_list(m)
            if (nat(j) ==  1 .and. .not. used(j)) then
              if (connected(i, j, RAH**2)) then
                nhb = nhb + 1
                h_b(nhb) = j
                used(j) = .true.
              end if
            end if
          end do
        else
          do j = 1, numat
            if (nat(j) ==  1 .and. .not. used(j)) then
              if (connected(i, j, RAH**2)) then
                nhb = nhb + 1
                h_b(nhb) = j
                used(j) = .true.
              end if
            end if
          end do
        end if
      end if
    end do
end subroutine find_XH_bonds
subroutine find_H__Y_bonds(acc_a, nacc_a, acc_b, nacc_b, bonding_a_h, nb_a_h, hblist1, hblist2, hblist3, max_h_bonds, nrpairs)
!
!  Find all sets of three atoms that form a hydrogen bond
!
!   acc_a:       All O and N atoms
!   bonding_a_h: Hydrogen atoms bonded to acc_a, not in any particular order
!
  use chanel_C, only : iw
  use funcon_C, only : pi
  use molkst_C, only : keywrd, method_pm7, numat, id
  use common_arrays_C, only : coord
  use hbond_neighbours_C, only : hb_nbr_ready, hb_nbr_rcut, hb_nbr_start, hb_nbr_list
  use hb_smooth_C, only : hbs_on, hbs_width
  implicit none
  integer :: nacc_a, nacc_b, nb_a_h, nrpairs, max_h_bonds
  integer :: acc_a(nacc_a), acc_b(nacc_b), bonding_a_h(nb_a_h), hblist1(max_h_bonds), hblist2(max_h_bonds), hblist3(max_h_bonds)
  integer:: ii, i, jj, j, kk, k, i1, numat_h, stat, j0, j1, k0, k1, ncand, m, n
  integer, parameter :: max_cand = 64
  integer :: cand(max_cand), cand_pos(max_cand)
  integer, allocatable :: pos_h(:)
  double precision :: RAH, cutoff
  logical, external :: connected
  double precision, external :: angle
  ! Neighbour-list route (isolated molecules): the hydrogen loop visits the
  ! covalent neighbours of i that are in bonding_a_h (in bonding_a_h order),
  ! and the acceptor loop the acc_b atoms in the 27 cells around i of a grid
  ! built over acc_b only (cell size = cutoff), gathered in ascending order:
  ! exactly the atoms the full scans would accept, in the same order.
  logical :: use_lists
  logical, allocatable :: is_h(:)
  integer :: gnx, gny, gnz, gncell, gc, gx, gy, gz, cx, cy, cz, nk
  double precision :: glo(3), ghi(3), ginv
  integer, allocatable :: gcell_of(:), gcell_start(:), gcell_atoms(:), gcount(:), kcand(:)
!
!  Duplicate detection: pairs are chained per hydrogen atom (hblist2), so the
!  "does (k,j,i) or (i,j,k) already exist" test only visits the pairs of hydrogen j
!  instead of all nrpairs (which made this routine O(nrpairs**2)).
!
  integer, allocatable :: head_h(:), next_pair(:)
  logical :: dup
  numat_h = 0
  do jj = 1, nb_a_h
    numat_h = max(numat_h, bonding_a_h(jj))
  end do
  allocate (head_h(max(1, numat_h)), next_pair(max_h_bonds), stat=stat)
  if (stat /= 0) then
    call mopend("Cannot allocate work arrays for hydrogen bonds")
    return
  end if
  head_h = 0
  next_pair = 0
  do i1 = 1, nrpairs   ! chain any pairs already present (nrpairs is normally 0 on entry)
    j = hblist2(i1)
    if (j >= 1 .and. j <= numat_h) then
      next_pair(i1) = head_h(j)
      head_h(j) = i1
    end if
  end do
  if (index(keywrd, "PM6-DH+") /= 0 ) then
      RAH = 1.4d0
      cutoff = 10.d0
    else if (method_PM7) then
      RAH = 1.4d0
      cutoff = 7.d0
    else
!
!  "cutoff" had been set to 7.0, but that had caused problems with the radial term "e_radial"
!  in H_bonds4.F90.  "e_radial" increases sharply beyond 5.5 Angstroms.
!
      RAH = 1.15d0
      cutoff = 5.5d0
    end if
    if (hbs_on) RAH = RAH + hbs_width
    use_lists = (id == 0 .and. hb_nbr_ready .and. hb_nbr_rcut >= RAH .and. nacc_b > 0)
    if (use_lists) then
      allocate (is_h(numat), pos_h(numat), kcand(nacc_b), stat=stat)
      if (stat /= 0) then
        use_lists = .false.
      else
        is_h = .false.
        pos_h = 0
        do jj = 1, nb_a_h
          if (bonding_a_h(jj) >= 1 .and. bonding_a_h(jj) <= numat) then
            if (.not. is_h(bonding_a_h(jj))) pos_h(bonding_a_h(jj)) = jj
            is_h(bonding_a_h(jj)) = .true.
          end if
        end do
      end if
    end if
    if (use_lists) then
      ! Cell grid over the acceptor atoms (acc_b), cell size = cutoff.
      glo = coord(1:3, acc_b(1))
      ghi = glo
      do kk = 2, nacc_b
        glo = min(glo, coord(1:3, acc_b(kk)))
        ghi = max(ghi, coord(1:3, acc_b(kk)))
      end do
      ginv = 1.d0/cutoff
      gnx = int((ghi(1) - glo(1))*ginv) + 1
      gny = int((ghi(2) - glo(2))*ginv) + 1
      gnz = int((ghi(3) - glo(3))*ginv) + 1
      if (dble(gnx)*dble(gny)*dble(gnz) > 16.d0*dble(nacc_b) + 1000.d0) then
        use_lists = .false.
      else
        gncell = gnx*gny*gnz
        allocate (gcell_of(nacc_b), gcell_start(gncell + 1), gcell_atoms(nacc_b), gcount(gncell), stat=stat)
        if (stat /= 0) then
          use_lists = .false.
        else
          gcount = 0
          do kk = 1, nacc_b
            k = acc_b(kk)
            cx = min(gnx - 1, max(0, int((coord(1, k) - glo(1))*ginv)))
            cy = min(gny - 1, max(0, int((coord(2, k) - glo(2))*ginv)))
            cz = min(gnz - 1, max(0, int((coord(3, k) - glo(3))*ginv)))
            gc = 1 + cx + gnx*(cy + gny*cz)
            gcell_of(kk) = gc
            gcount(gc) = gcount(gc) + 1
          end do
          gcell_start(1) = 1
          do gc = 1, gncell
            gcell_start(gc + 1) = gcell_start(gc) + gcount(gc)
          end do
          gcount = 0
          do kk = 1, nacc_b   ! ascending kk => cell members ascending (acc_b is ascending)
            gc = gcell_of(kk)
            gcell_atoms(gcell_start(gc) + gcount(gc)) = acc_b(kk)
            gcount(gc) = gcount(gc) + 1
          end do
        end if
      end if
    end if
    do ii = 1, nacc_a
      i = acc_a(ii)   !  i = Acceptor atom bonded to H
      ncand = 0
      nk = -1
      if (use_lists) then
        ! Hydrogens of bonding_a_h within the covalent list of i, visited in
        ! bonding_a_h order (the order of the original loop); more than
        ! max_cand candidates falls back to the full scan for this atom.
        do m = hb_nbr_start(i), hb_nbr_start(i + 1) - 1
          j = hb_nbr_list(m)
          if (.not. is_h(j)) cycle
          if (ncand == max_cand) then
            ncand = -1
            exit
          end if
          n = ncand
          do while (n >= 1)
            if (cand_pos(n) <= pos_h(j)) exit
            cand(n + 1) = cand(n)
            cand_pos(n + 1) = cand_pos(n)
            n = n - 1
          end do
          cand(n + 1) = j
          cand_pos(n + 1) = pos_h(j)
          ncand = ncand + 1
        end do
      end if
      if (use_lists .and. ncand >= 0) then
        j0 = 1
        j1 = ncand
      else
        j0 = 1
        j1 = nb_a_h
      end if
      do jj = j0, j1
        if (use_lists .and. ncand >= 0) then
          j = cand(jj)
        else
          j = bonding_a_h(jj)   !  j = Hydrogen bond to acceptor atom
        end if
        if (connected(i, j, RAH**2)) then
          if (use_lists .and. nk < 0) then
            ! Acceptor candidates around i: the 27 grid cells, merged into
            ! ascending atom order (cells' member lists are ascending).
            cx = min(gnx - 1, max(0, int((coord(1, i) - glo(1))*ginv)))
            cy = min(gny - 1, max(0, int((coord(2, i) - glo(2))*ginv)))
            cz = min(gnz - 1, max(0, int((coord(3, i) - glo(3))*ginv)))
            nk = 0
            do gz = max(0, cz - 1), min(gnz - 1, cz + 1)
              do gy = max(0, cy - 1), min(gny - 1, cy + 1)
                do gx = max(0, cx - 1), min(gnx - 1, cx + 1)
                  gc = 1 + gx + gnx*(gy + gny*gz)
                  do m = gcell_start(gc), gcell_start(gc + 1) - 1
                    k = gcell_atoms(m)
                    n = nk
                    do while (n >= 1)
                      if (kcand(n) <= k) exit
                      kcand(n + 1) = kcand(n)
                      n = n - 1
                    end do
                    kcand(n + 1) = k
                    nk = nk + 1
                  end do
                end do
              end do
            end do
          end if
          if (use_lists) then
            k0 = 1
            k1 = nk
          else
            k0 = 1
            k1 = nacc_b
          end if
          do kk = k0, k1
            if (use_lists) then
              k = kcand(kk)
            else
              k = acc_b(kk)
            end if
            if (k /= i) then
              if (connected(k, i, cutoff**2)) then
                if (angle(k,j,i) > pi*0.5d0) then
!
!  Eliminate bonds of type O(n) - H - O(m) if O(m) - H - O(n) exists
!
                  dup = .false.
                  i1 = head_h(j)
                  do while (i1 > 0)
                    if ((hblist1(i1) == k .and. hblist3(i1) == i) .or. &
                        (hblist1(i1) == i .and. hblist3(i1) == k)) then
                      dup = .true.
                      exit
                    end if
                    i1 = next_pair(i1)
                  end do
!  HB-SMOOTH: both kept, the second weighted by 1 - S(its X-H) (hbs_weight)
                  if (dup .and. .not. hbs_on) cycle
                  nrpairs = nrpairs + 1 !  k = Distant acceptor atom
                  if (nrpairs > max_h_bonds) then
                    call mopend("The default array size for hydrogen bonds is too small")
                    write(iw,'(9x,a,i6,a,i6)')" Array size:", max_h_bonds,", estimated size needed:", &
                      nint(float(max_h_bonds)*float(nacc_a)/float(ii))
                    nrpairs = nrpairs - 1
                    return
                  end if
                  hblist3(nrpairs) = k ! O or N hydrogen-bonded to hydrogen j
                  hblist2(nrpairs) = j ! H singly bonded to i
                  hblist1(nrpairs) = i ! O or N of single bond to H
                  next_pair(nrpairs) = head_h(j)
                  head_h(j) = nrpairs
                end if
              end if
            end if
          end do
        end if
      end do
    end do
    return
  end subroutine find_H__Y_bonds

  function truncation(R, limit, spread)
!
!  Truncation has the values:
!
!  limit, when R < limit - spread
!  greater than R when R is in the range: limit - spread < R < limit + spread
!  R, when R > limit + spread
!
!  At limit + spread, the slope of truncation is 1, i.e., equal to the slope for R > limit + spread
!  At limit - spread, the slope is zero, i.e., equal to the slope of the constant "limit"
!
  implicit none
  double precision, intent(in) :: R, limit, spread
  double precision :: truncation, a, b
    a = limit - spread
    b = limit + spread
    if (R < b) then
      if (R < a) then
        truncation = limit
      else
        truncation = limit + (limit - a)/(a - b)**2*(R - a)**2
      end if
    else
      truncation = R
    end if
    return
  end function truncation



  subroutine all_h_bonds(hblist1, hblist2, hblist3, max_h_bonds, nrpairs, covrad)
!
!  all_h_bonds detects all potential hydrogen bonds.  A hydrogen bond is a set of three atoms,
!  an oxygen or nitrogen, a hydrogen, and an oxygen or nitrogen atom.  The hydrogen atom must
! be within RAH Angstroms of either an oxygen or a nitrogen atom.
!
!  On exit:
!
!    nrpairs: number of pairs of atoms
!    hblist1: Atom number of oxygen or nitrogen attached to hydrogen
!    hblist2: Atom number of hydrogen atom involved in hydrogen bonding
!    hblist3: Atom number ofoxygen or nitrogen hydrogen bonded to the hydrogen atom
!
!    covrad:  scaled covalent radii used by "bonding" (see Hydrogen_bond_corrections);
!             they set the range of the neighbour lists built here for find_XH_bonds
!             and setup_DH_Plus.
!
  use common_arrays_C, only: bonding_a_h, bonding_b_h, acceptor_a, acceptor_b, coord, nat
  use molkst_C, only : numat, line, moperr, id
  use chanel_C, only : iw
  use hbond_neighbours_C, only : hb_nbr_build, hb_nbr_clear
  use hb_smooth_C, only : hbs_on, hbs_width
  implicit none
    integer, intent (in) :: max_h_bonds
    integer, intent (out) :: hblist1(max_h_bonds), hblist2(max_h_bonds), hblist3(max_h_bonds), nrpairs
    double precision, intent (in) :: covrad(94)
!
!  Local variables
!
    integer :: i, nacceptor_a, nbonding_a_h
    double precision :: rcut, cmax
!
!  Neighbour lists (isolated molecules only): must be a superset of every
!  "distance < bonding" and "connected(i, j, RAH**2)" test used later, so the range
!  is twice the largest scaled covalent radius present, or RAH (1.4), whichever is larger,
!  with a small margin against rounding at the boundary.
!
    call hb_nbr_clear()
    if (id == 0) then
      cmax = 0.d0
      do i = 1, numat
        if (nat(i) >= 1 .and. nat(i) <= 94) cmax = max(cmax, covrad(nat(i)))
      end do
      rcut = max(1.4d0, 2.d0*cmax)*1.05d0 + 0.01d0
      if (hbs_on) rcut = rcut + hbs_width
      call hb_nbr_build(numat, coord, rcut)
    end if
!
!  Work out list of of potential hydrogen bonds
!
!   First, find all N-H and O-H groups
!
    if (allocated(acceptor_a))   deallocate(acceptor_a)
    if (allocated(acceptor_b))   deallocate(acceptor_b)
    if (allocated(bonding_a_h))  deallocate(bonding_a_h)
    if (allocated(bonding_b_h))  deallocate(bonding_b_h)
    allocate (acceptor_a(numat*2), acceptor_b(numat*2), bonding_a_h(numat*2), &
      bonding_b_h(numat*2), stat=i)
    if (i /= 0) then
      line = " Cannot allocate arrays for hydrogen bonds"
      write(iw,*)" Cannot allocate arrays for hydrogen bonds"
      call to_screen(trim(line))
      call mopend(trim(line))
      return
    end if
    call find_XH_bonds(acceptor_a, nacceptor_a, bonding_a_h, nbonding_a_h)
!
!  acceptor_a now holds the list of acceptor O and N atoms (for the first fragment)
!  acceptor_b now holds the list of acceptor O and N atoms (for the second fragment, if it exists)
!  bonding_a_h now holds the list of H atoms attached to an O or N (for the first fragment)
!  bonding_b_h now holds the list of H atoms attached to an O or N (for the second fragment, if it exists)
!
!
!  Find if there is a hydrogen bond
!
    nrpairs = 0
    call find_H__Y_bonds(acceptor_a, nacceptor_a, acceptor_a, nacceptor_a, &
      bonding_a_h, nbonding_a_h, hblist1, hblist2, hblist3, max_h_bonds, nrpairs)
    if (moperr) return
  end subroutine all_h_bonds

  double precision function distance(a, b)
    use common_arrays_C, only: coord, tvec, cell_ijk, Vab
    use molkst_C, only : id, l1u, l2u, l3u, temp_1, temp_2, temp_3
    implicit none
      integer :: a,  b
      integer :: ik, jk, kl, k, lo(3), hi(3), lu(3), n0(3)
      double precision :: coord1(3), sum, d(3), f(3), rad
      double precision, save :: tvec_rv(3,3) = 0.d0, rv(3,3) = 0.d0, rv_norm(3) = 0.d0
      integer, save :: id_rv = -1
      if (id == 0) then
        temp_1 = coord(1, a)-coord(1, b)
        temp_2 = coord(2, a)-coord(2, b)
        temp_3 = coord(3, a)-coord(3, b)
        distance = sqrt(temp_1**2 + temp_2**2 + temp_3**2)
        Vab(:) = coord(:, a) - coord(:, b)
      else
!
!  Only the cells that can hold the nearest image are searched: with r_k the dual vectors of the
!  translation vectors and f_k = r_k.(coord(a) - coord(b)), an image (i_1, i_2, i_3) is at least
!  |f_k + i_k|/|r_k| away, so none beyond |f_k + i_k| = D |r_k| beats the image at distance D
!  nearest to the fractional offset.  The loop order and arithmetic are those of the full search
!  over -l1u..l1u (etc.), so the result, ties included, is the same.
!
        if (id /= id_rv .or. any(tvec /= tvec_rv)) call set_rv()
        lu = (/l1u, l2u, l3u/)
        d = coord(:, a) - coord(:, b)
        do k = 1, 3
          if (k <= id) then
            f(k) = rv(1, k)*d(1) + rv(2, k)*d(2) + rv(3, k)*d(3)
            n0(k) = max(-lu(k), min(lu(k), -nint(f(k))))
          else
            f(k) = 0.d0
            n0(k) = 0
          end if
        end do
        coord1(:) = coord(:, a) + tvec(:, 1)*n0(1) + tvec(:, 2)*n0(2) + tvec(:, 3)*n0(3)
        sum = sqrt((coord1(1)-coord(1, b))**2 + (coord1(2)-coord(2, b))**2 + (coord1(3)-coord(3, b))**2)
        do k = 1, 3
          if (k <= id) then
            rad = sum*rv_norm(k)*(1.d0 + 1.d-10) + 1.d-10
            lo(k) = max(-lu(k), ceiling(-f(k) - rad))
            hi(k) = min(lu(k), floor(-f(k) + rad))
          else
            lo(k) = -lu(k)
            hi(k) = lu(k)
          end if
          if (lo(k) > hi(k)) then
            lo = -lu
            hi = lu
            exit
          end if
        end do
        distance = 1.d6
        do ik = lo(1), hi(1)
          do jk = lo(2), hi(2)
            do kl = lo(3), hi(3)
              coord1(:) = coord(:, a) + tvec(:, 1)*ik + tvec(:, 2)*jk + tvec(:, 3)*kl
              sum =  (coord1(1)-coord(1, b))**2 &
                   + (coord1(2)-coord(2, b))**2 &
                   + (coord1(3)-coord(3, b))**2
              if (sum < distance) then
                distance = sum
                temp_1 = coord1(1)-coord(1, b)
                temp_2 = coord1(2)-coord(2, b)
                temp_3 = coord1(3)-coord(3, b)
                Vab(:) = coord1(:)-coord(:, b)
                cell_ijk(1) = ik
                cell_ijk(2) = jk
                cell_ijk(3) = kl
              end if
            end do
          end do
        end do
        distance = sqrt(distance)
      end if
  contains
    ! Dual vectors r_k of the id translation vectors (r_k.tvec(:, j) = delta_kj, in their span).
    subroutine set_rv()
      double precision :: g11, g12, g22, det, c(3)
      rv = 0.d0
      if (id == 1) then
        rv(:, 1) = tvec(:, 1)/(tvec(1, 1)**2 + tvec(2, 1)**2 + tvec(3, 1)**2)
      else if (id == 2) then
        g11 = dot_product(tvec(:, 1), tvec(:, 1))
        g12 = dot_product(tvec(:, 1), tvec(:, 2))
        g22 = dot_product(tvec(:, 2), tvec(:, 2))
        det = g11*g22 - g12**2
        rv(:, 1) = (g22*tvec(:, 1) - g12*tvec(:, 2))/det
        rv(:, 2) = (g11*tvec(:, 2) - g12*tvec(:, 1))/det
      else
        c = (/tvec(2, 2)*tvec(3, 3) - tvec(3, 2)*tvec(2, 3), tvec(3, 2)*tvec(1, 3) - tvec(1, 2)*tvec(3, 3), &
              tvec(1, 2)*tvec(2, 3) - tvec(2, 2)*tvec(1, 3)/)
        det = dot_product(tvec(:, 1), c)
        rv(:, 1) = c/det
        rv(:, 2) = (/tvec(2, 3)*tvec(3, 1) - tvec(3, 3)*tvec(2, 1), tvec(3, 3)*tvec(1, 1) - tvec(1, 3)*tvec(3, 1), &
                     tvec(1, 3)*tvec(2, 1) - tvec(2, 3)*tvec(1, 1)/)/det
        rv(:, 3) = (/tvec(2, 1)*tvec(3, 2) - tvec(3, 1)*tvec(2, 2), tvec(3, 1)*tvec(1, 2) - tvec(1, 1)*tvec(3, 2), &
                     tvec(1, 1)*tvec(2, 2) - tvec(2, 1)*tvec(1, 2)/)/det
      end if
      do k = 1, 3
        rv_norm(k) = sqrt(rv(1, k)**2 + rv(2, k)**2 + rv(3, k)**2)
      end do
      tvec_rv = tvec
      id_rv = id
    end subroutine set_rv
  end function distance
  double precision function angle(a, b, c)
    use common_arrays_C, only: coord
      integer :: a,  b,  c
      call bangle(coord, a, b, c, angle)
  end
  double precision function torsion(i, j, k, l)
      use common_arrays_C, only: coord
      integer :: i,  j,  k,  l
      call dihed (coord, i, j, k, l, torsion)
  end

  double precision function bonding(x, y, covrad)
    use common_arrays_C, only: nat
    implicit none
    integer,  INTENT(IN) :: x, y
    double precision :: covrad(94)
      bonding = covrad(nat(x)) + covrad(nat(y))
    return
  end function bonding

  subroutine prt_hbonds(D, H, A, energy)
  use common_arrays_C, only: nat, txtatm, H_txt, H_energy
  use molkst_C, only : numat, keywrd, numcal, P_hbonds, maxtxt
  use elemts_C, only: elemnt
  implicit none
  integer, intent (in) :: D, H, A
  double precision, intent (in) :: energy
!
!  Local
!
  integer :: icalcn = -1
  double precision :: cutoff, sum1
  double precision, external :: distance, reada
  logical :: prt_first
  save :: prt_first, cutoff, icalcn
    if (icalcn /= numcal) then
      icalcn = numcal
      if (allocated(H_txt)) deallocate (H_txt, H_energy)
      prt_first = .true.
      allocate(H_txt(numat), H_energy(numat))
      P_hbonds = 0
    end if
    if (prt_first) then
      prt_first = .false.
      cutoff = reada(keywrd, index(keywrd," DISP("))
      cutoff = -abs(cutoff)
      P_Hbonds = 0
    end if
    if (energy > -0.5d0) return
    sum1 = distance(D,H)
    P_Hbonds = min(numat, P_Hbonds + 1)
    if (maxtxt < 2) then    
      write(H_txt(P_Hbonds),'(2x,a,i5,3x,a,f15.3,6x,a,i5,3x,a,12x,a,i5,3x,a,10x, f7.2,a)') &
        "Atom No.:", D, elemnt(nat(D)), sum1, "Atom No.:", H, elemnt(nat(H)),   &
        "Atom No.:", A, elemnt(nat(A)), energy, " Kcal/mol"
    else
      write(H_txt(P_Hbonds),'(a,2x,f6.3,3x,a,3x,a,3x, f7.2,a)')""""//txtatm(D)(:maxtxt)//"""", sum1,  &
      """"//txtatm(H)(:maxtxt)//"""", """"//txtatm(A)(:maxtxt)//"""", energy, " Kcal/mol"
    end if
    H_energy(P_Hbonds) = energy
    return
  end subroutine prt_hbonds
