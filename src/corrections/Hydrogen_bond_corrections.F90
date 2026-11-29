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

double precision function Hydrogen_bond_corrections(l_grad, prt)
!
!    Add in hydrogen-bond corrections
!
  use molkst_C, only : numat, E_hb, N_Hbonds, method_pm7, l123, l1u, l2u, l3u, &
    method_pm6_dh_plus, method_pm6_dh2, method_pm6_d3h4, method_pm6_d3h4x, method_pm6_dh2x, &
    line, id, numcal, method_pm6_org, hb_smooth, keywrd
  use parameters_C, only : tore
  use common_arrays_C, only: coord, nat, q, p, hblist, dxyz, cell_ijk
  use mozyme_section_timers, only : mozyme_section_timer_begin, mozyme_section_timer_end
  use hb_smooth_C, only : hbs_on, hbs_bonds_enabled, hbs_covrad, hbs_n, hbs_size, hbs_list, hbs_nra, hbs_nrb, &
    hbs_nmarg, hbs_marg, hbs_cand, hbs_weight
#ifdef GPU
  use iso_c_binding, only : c_int, c_double
  use chanel_C, only : iw
  use funcon_C, only : a0, eV, fpc_9
  use mozyme_gpu_gradient, only : mozyme_gpu_disp_enabled, mozyme_gpu_disp_check_enabled
#endif
  implicit none
  logical, intent (in) :: l_grad, prt
!
! Local variables
!
  integer :: i, j, k, l, D, H, A, nd_list, d_list(40), d_l(20), i_cell, ii, iii, kkkk, &
    nrpairs, max_h_bonds, icalcn = -1, last_cand
  double precision :: w_e, e_cand
  logical :: n_h_bonds, first = .true., smooth_hb
  integer, allocatable :: nrbondsa(:), nrbondsb(:)
  double precision :: EC, ER, vector(numat), sum, sum1, delta = 1.d-5, covrad(94), hb_timer
  double precision, external :: EC_plus_ER, EH_plus_blend, h_bonds4
  logical, external :: connected
#ifdef GPU
  interface
    function mopac_cuda_dh_plus_hbonds(numat_c, nrpairs_c, max_c, nat_c, coord_c, hblist_c, &
        nra_c, nrb_c, pm7_c, lgrad_c, delta_c, a0_c, ev_c, fpc9_c, e_c, nhb_c, dxyz_c, ms_c) &
        bind(C, name='mopac_cuda_dh_plus_hbonds') result(rc)
      use iso_c_binding, only : c_int, c_double
      integer(c_int), value :: numat_c, nrpairs_c, max_c, pm7_c, lgrad_c
      integer(c_int) :: nat_c(*), hblist_c(*), nra_c(*), nrb_c(*), nhb_c
      real(c_double), value :: delta_c, a0_c, ev_c, fpc9_c
      real(c_double) :: coord_c(*), dxyz_c(*), e_c, ms_c
      integer(c_int) :: rc
    end function mopac_cuda_dh_plus_hbonds
  end interface
  integer(c_int), allocatable :: nat_c(:)
  integer(c_int) :: rc, nhb_c
  real(c_double) :: e_c, ms_c
  double precision, allocatable :: dxyz_ref(:), dxyz_gpu(:)
  double precision :: gpu_timer, e_gpu, gmax
  logical :: gpu_check, gpu_done
#endif

  save
   data covrad /&
  &0.32d0,  0.46d0,  1.20d0,  0.94d0,  0.77d0,  0.75d0,  0.71d0,  0.63d0,  0.64d0,  0.67d0, &
  &1.40d0,  1.25d0,  1.13d0,  1.04d0,  1.10d0,  1.02d0,  0.99d0,  0.96d0,  1.76d0,  1.54d0, &
  &1.33d0,  1.22d0,  1.21d0,  1.10d0,  1.07d0,  1.04d0,  1.00d0,  0.99d0,  1.01d0,  1.09d0, &
  &1.12d0,  1.09d0,  1.15d0,  1.10d0,  1.14d0,  1.17d0,  1.89d0,  1.67d0,  1.47d0,  1.39d0, &
  &1.32d0,  1.24d0,  1.15d0,  1.13d0,  1.13d0,  1.08d0,  1.15d0,  1.23d0,  1.28d0,  1.26d0, &
  &1.26d0,  1.23d0,  1.32d0,  1.31d0,  2.09d0,  1.76d0,  1.62d0,  1.47d0,  1.58d0,  1.57d0, &
  &1.56d0,  1.55d0,  1.51d0,  1.52d0,  1.51d0,  1.50d0,  1.49d0,  1.49d0,  1.48d0,  1.53d0, &
  &1.46d0,  1.37d0,  1.31d0,  1.23d0,  1.18d0,  1.16d0,  1.11d0,  1.12d0,  1.13d0,  1.32d0, &
  &1.30d0,  1.30d0,  1.36d0,  1.31d0,  1.38d0,  1.42d0,  2.01d0,  1.81d0,  1.67d0,  1.58d0, &
  &1.52d0,  1.53d0,  1.54d0,  1.55d0 /
!
  if (first) then
    covrad = 4.d0/3.d0*covrad !  This must be done once per entire run
    first = .false.
  end if
  if (icalcn /= numcal) then
    max_h_bonds = 0
    do j = 1, numat
      if (nat(j) == 8 .or. nat(j) == 7) max_h_bonds = max_h_bonds + 1
    end do
    if (id == 0) then
      max_h_bonds = max_h_bonds*125
    else
      max_h_bonds = max_h_bonds*250
    end if
  end if
  if (max_h_bonds == 0) then
    Hydrogen_bond_corrections = 0.d0
    return
  end if
  if (allocated(nrbondsa))   deallocate(nrbondsa)
  if (allocated(nrbondsb))   deallocate(nrbondsb)
  if (allocated(hblist))     deallocate(hblist)
  allocate (hblist(max_h_bonds,10), nrbondsa(max_h_bonds), nrbondsb(max_h_bonds), stat=i)
    if (i /= 0) then
    line = " Cannot allocate arrays for PM6-DH+"
    call to_screen(trim(line))
    call mopend(trim(line))
    Hydrogen_bond_corrections = 0.d0
    return
  end if
  hblist(:,:) = 0
  nrpairs = 0
  hb_smooth = (Index (keywrd, " HB-SMOOTH") /= 0)
!  HB-SMOOTH also switches the bonds the correction takes from the distances (hb_smooth_C)
  hbs_on = hb_smooth .and. (method_pm6_dh_plus .or. method_PM7) .and. id == 0 .and. hbs_bonds_enabled()
  hbs_covrad = covrad
  if (method_pm6_dh_plus .or. method_PM7) then
    call mozyme_section_timer_begin('hbonds_find_pairs', hb_timer)
    call all_h_bonds(hblist(1,1), hblist(1,9), hblist(1,5), max_h_bonds, nrpairs, covrad)
    call mozyme_section_timer_end('hbonds_find_pairs', hb_timer)
    call mozyme_section_timer_begin('hbonds_setup_dh_plus', hb_timer)
    if (hbs_on) then
      call hbs_expand(nrpairs, covrad)
    else
      call setup_DH_Plus(nrpairs, nrbondsa, nrbondsb, n_h_bonds, covrad)
    end if
    call mozyme_section_timer_end('hbonds_setup_dh_plus', hb_timer)
  else
    call all_h_bonds(hblist(1,1), hblist(1,2), hblist(1,3), max_h_bonds, nrpairs, covrad)
  end if
  call mozyme_section_timer_begin('hbonds_energy_grad', hb_timer)
#ifdef GPU
  !
  !  GPU path (PM6-DH+ / PM7, non-periodic, no per-bond printout): pair
  !  energies and the finite-difference gradient on the device; same
  !  arithmetic as EH_plus below, summation order of dxyz differs (atomics).
  !  MOPAC_GPU_DISP_CHECK=1 runs the CPU loop too, prints the differences and
  !  keeps the CPU result.
  !
  gpu_done = .false.
  if ((method_pm6_dh_plus .or. method_pm7) .and. id == 0 .and. .not. prt .and. .not. hbs_on .and. &
      nrpairs > 0 .and. mozyme_gpu_disp_enabled()) then
    gpu_check = mozyme_gpu_disp_check_enabled()
    allocate(nat_c(numat))
    nat_c = int(nat(1:numat), kind=c_int)
    if (gpu_check .and. l_grad) then
      allocate(dxyz_ref(3*numat))
      dxyz_ref(1:3*numat) = dxyz(1:3*numat)
    end if
    e_c = 0.d0
    ms_c = 0.d0
    nhb_c = 0_c_int
    call mozyme_section_timer_begin('hbonds_gpu', gpu_timer)
    rc = mopac_cuda_dh_plus_hbonds(int(numat, kind=c_int), int(nrpairs, kind=c_int), &
      int(max_h_bonds, kind=c_int), nat_c, coord, hblist, nrbondsa, nrbondsb, &
      merge(1_c_int, 0_c_int, method_PM7) + merge(2_c_int, 0_c_int, hb_smooth), &
      merge(1_c_int, 0_c_int, l_grad), delta, &
      a0, eV, fpc_9, e_c, nhb_c, dxyz, ms_c)
    call mozyme_section_timer_end('hbonds_gpu', gpu_timer)
    deallocate(nat_c)
    if (rc == 0) then
      gpu_done = .true.
      if (gpu_check) then
        e_gpu = e_c
        if (l_grad) then
          allocate(dxyz_gpu(3*numat))
          dxyz_gpu(1:3*numat) = dxyz(1:3*numat)
          dxyz(1:3*numat) = dxyz_ref(1:3*numat)
        end if
        ! fall through to the CPU loop (kept as the result), then compare
      else
        E_hb = e_c
        N_Hbonds = int(nhb_c)
        Hydrogen_bond_corrections = E_hb
        call mozyme_section_timer_end('hbonds_energy_grad', hb_timer)
        return
      end if
    end if
    if (allocated(dxyz_ref) .and. .not. gpu_done) deallocate(dxyz_ref)
  end if
#endif
  if (method_pm6_dh2 .or. method_pm6_dh2x) then
    call chrge (p, vector)  ! PM6-DH2 needs partial charges
    do i = 1, numat
      j = nat(i)
      q(i) = tore(j) - vector(i)
    end do
  end if
!
!  Calculate Hydrogen bond energy correction
!
!    The hydrogen-bond acceptor types are as follows:
!
!    (1) nitrogen with no hydrogens bonded to it (mostly in aromatic rings) interacting with any hydrogen,
!    (2) nitrogen with one hydrogen (secondary amines) interacting with any hydrogen,
!    (3) nitrogen with two or more hydrogens (primary amines, ammonia) interacting with any hydrogen,
!    (4) oxygen except carbonyl interacting with HN,
!    (5) carbonyl oxygen interacting with HN,
!    (6) oxygen interacting with HO hydrogen different from 7 and 8,
!    (7) oxygen interacting with H in a water molecule, and
!    (8) oxygen interacting with H in a carboxyl group.
!

  N_Hbonds = 0
  E_hb = 0.d0
  if (hbs_on) then
!
!  HB-SMOOTH entries (hbs_expand): energy weighted by hbs_weight; the gradient by forward differences of the
!  weighted energy, over the atoms of the entry and of its decisions
!
    last_cand = 0
    e_cand = 0.d0
    do ii = 1, hbs_n
      if (hbs_cand(ii) /= last_cand) then
        if (e_cand < -1.d0) N_Hbonds = N_Hbonds + 1
        last_cand = hbs_cand(ii)
        e_cand = 0.d0
      end if
      w_e = hbs_weight(ii, 1.4d0)
      if (w_e == 0.d0) cycle
      H = hbs_list(ii, 9)
      sum = w_e*EH_plus_blend(ii, hbs_list, hbs_size, hbs_nra, hbs_nrb)
      E_hb = E_hb + sum
      e_cand = e_cand + sum
      if (prt) call prt_hbonds(hbs_list(ii, 5), H, hbs_list(ii, 1), sum)
      if (.not. l_grad .or. sum == 0.d0) cycle
      nd_list = 0
      do i = 1, 9 + 3*hbs_nmarg(ii)
        if (i <= 9) then
          j = hbs_list(ii, i)
        else
          j = hbs_marg(1 + mod(i - 10, 3), 1 + (i - 10)/3, ii)
        end if
        if (j <= 0) cycle
        do l = 1, nd_list
          if (d_list(l) == j) exit
        end do
        if (l > nd_list) then
          nd_list = nd_list + 1
          d_list(nd_list) = j
        end if
      end do
      do j = 1, nd_list
        k = d_list(j)
        if (.not. connected(H, k, 8.d0**2)) cycle
        do i = 1, 3
          coord(i,k) = coord(i,k) + delta
          sum1 = hbs_weight(ii, 1.4d0)*EH_plus_blend(ii, hbs_list, hbs_size, hbs_nra, hbs_nrb)
          dxyz((k - 1)*3 + i) = dxyz((k - 1)*3 + i) + (sum1 - sum)/delta
          coord(i,k) = coord(i,k) - delta
        end do
      end do
    end do
    if (e_cand < -1.d0) N_Hbonds = N_Hbonds + 1
    nrpairs = 0
  end if
  smooth_hb = .not. (method_pm6_dh_plus .or. method_pm7) .and. &
    (method_pm6_d3h4 .or. method_pm6_d3h4x .or. method_pm6_org)
  do ii = 1, nrpairs
    if (method_pm6_dh_plus .or. method_pm7) then
      H = hblist(ii,9)
      A = hblist(ii,1)
      D = hblist(ii,5)
      sum = EH_plus_blend(ii, hblist, max_h_bonds, nrbondsa, nrbondsb)
      E_hb = E_hb + sum
      nd_list=0
      do i = 1, 9
        if (hblist(ii,i) > 0) then
          j = hblist(ii,i)
          do l = 1, nd_list
            if (d_list(l) == j) exit
          end do
          if (l > nd_list) then
            nd_list = nd_list + 1
            d_list(nd_list) = hblist(ii,i)
          end if
        end if
      end do
    else
      H = hblist(ii,2)
      A = hblist(ii,3)
      D = hblist(ii,1)
      if (method_pm6_d3h4 .or. method_pm6_d3h4x .or. method_pm6_org) then
        sum = H_bonds4(H, A, D, d_list, nd_list)
        E_hb = E_hb + sum
      else
        sum = EC_plus_ER(hblist(ii,1), hblist(ii,2), hblist(ii,3), q(hblist(ii,2)), q(hblist(ii,3)), EC, ER, d_list, nd_list)
        E_hb = E_hb + EC + ER
      end if

    end if
    if (sum < -1.d0) N_Hbonds = N_Hbonds + 1
    if (prt) call prt_hbonds(D, H, A, sum)
!
! Add in gradient contribution, if requested
!
!   Every bond with an energy counts: the weak ones (|E| < 0.01) have gradients too; leaving
!   them out put the H-bond gradient of a urea cluster off by up to 2.6% (PM6-D3H4) and 2%
!   (PM7).  H_bonds4 (PM6-D3H4) is smooth, so the displaced energy also counts when the bond
!   switches off; the other H-bond terms (PM7, PM6-DH+, PM6-DH2) have steps, and keep skipping
!   displaced energies below 1e-5.
    if (l_grad .and. sum /= 0.d0) then
      do j = 1, nd_list
        k = d_list(j)
        iii = l123*(k - 1)
        if (connected(H, k, 8.d0**2)) then
!
!   kkkk is the cell that atom k is in, relative to atom H
!
          kkkk = (l3u - cell_ijk(3)) + (2*l3u + 1)*(l2u - cell_ijk(2) + (2*l2u + 1)*(l1u - cell_ijk(1)))
          i_cell = iii + kkkk
!
!  Delta is 10^(-5).  During the evaluation of simple functions such as sqrt and acos, half of the precision is lost
!  This means that, instead of 16 digits of precision, there are only 8.  Tests with delta = 10^(-8) showed severe errors
!  in the derivatives.  The "ideal" value of delta should be 10^(-4), but 10^(-5) was selected by JJPS as the best compromise,
!  based on finding the middle of the plateau of constant derivatives.
!
          do i = 1, 3
            coord(i,k) = coord(i,k) + delta
            if (method_pm6_dh_plus .or. method_pm7) then
              sum1 = EH_plus_blend(ii, hblist, max_h_bonds, nrbondsa, nrbondsb)
            else if (method_pm6_d3h4 .or. method_pm6_d3h4x .or. method_pm6_org) then
              sum1 = H_bonds4(H, A, D, d_l, l)
            else
              sum1 = EC_plus_ER(D, H, A, q(H), q(A), EC, ER, d_l, l)
            end if
            if (smooth_hb .or. abs(sum1) > 1.d-5) then
              sum1 = (sum1 - sum)/delta
              dxyz(i_cell*3 + i) = dxyz(i_cell*3 + i) + sum1
            end if
            coord(i,k) = coord(i,k) - delta
          end do
        end if
      end do
    end if
  end do
  call mozyme_section_timer_end('hbonds_energy_grad', hb_timer)
#ifdef GPU
  if (gpu_done) then
    gmax = 0.d0
    if (l_grad) then
      gmax = maxval(abs(dxyz(1:3*numat) - dxyz_gpu(1:3*numat)))
      deallocate(dxyz_gpu, dxyz_ref)
    end if
    write (iw, '(1x,a,f14.6,a,f14.6,a,es12.4,a,i0,a,i0,a,es12.4,a,f10.3)') &
      '[MOZYME GPU hbond] check E_gpu=', e_gpu, ' E_cpu=', E_hb, ' dE=', e_gpu - E_hb, &
      ' N_gpu=', int(nhb_c), ' N_cpu=', N_Hbonds, ' max_abs_dgrad=', gmax, ' ms=', ms_c
    call flush(iw)
  end if
#endif
  Hydrogen_bond_corrections = E_hb
  return
  end function Hydrogen_bond_corrections
  subroutine setup_DH_Plus(nrpairs, nrbondsa, nrbondsb, l_h_bonds, covrad)
  use molkst_C, only : numat, id
  use common_arrays_C, only: hblist
  use hbond_neighbours_C, only : hb_nbr_ready, hb_nbr_rcut, hb_nbr_start, hb_nbr_list
  use hb_smooth_C, only : hb_bonded, hb_farther
  implicit none
  integer :: nrpairs, nrbondsa(nrpairs), nrbondsb(nrpairs)
  logical :: l_h_bonds
  double precision covrad(94)
!
!   Local variables
!
  integer :: i, j, i1, k, l, m, m0, m1, bondlist(10,3), nrbondsc, cur_atom
  double precision :: xh_dist, sum, sum1, old_dist
  double precision, external :: distance, bonding
  logical :: hbs1_ok, hbs2_ok, use_nbr, take
!
!  Solids: the atoms bonded to each atom (distance < bonding, ascending), found by one scan
!  of all atoms the first time the atom is needed in this call.  Each search below then
!  visits those atoms only, in the same order, so the result is that of the full scan
!  (urea crystal, 768 atoms: the full scans with periodic distances took 1.5 s per call).
!  nbc = -1: not scanned yet; -2: more than max_bc bonded atoms, scan all atoms.
!
  integer, parameter :: max_bc = 24
  integer, allocatable :: nbc(:), bc(:,:)
  hbs1_ok = .false.
  hbs2_ok = .false.
  cur_atom = 0
!
!  The covalent-bond searches below visit either all atoms (1..numat) or, for isolated
!  molecules with neighbour lists available, only the atoms within hb_nbr_rcut of the
!  reference atom, in ascending order.  all_h_bonds builds the lists with a range
!  larger than any bonding(j, x) in the molecule, so both paths give the same bondlist.
!
  use_nbr = (id == 0 .and. hb_nbr_ready .and. hb_nbr_rcut > 0.d0)
  if (id /= 0) then
    allocate(nbc(numat), bc(max_bc, numat))
    nbc = -1
  end if
!
!  Identify atoms associated with the hydrogen bonds
!
  do i = 1, nrpairs
    nrbondsa(i) = 0
    nrbondsb(i) = 0
    bondlist(:,  :) = 0
    call nbr_range(hblist(i, 1), m0, m1)
    do m = m0, m1
      j = nbr_atom(m)
      if (hblist(i, 1) /= j .and. hb_bonded(j, hblist(i, 1), covrad)) then
!
!  Atom j is covalently bonded to atom hblist(i,1) (either the H bond donor or accepter)
!
        nrbondsa(i) = nrbondsa(i) + 1
        bondlist(nrbondsa(i), 1) = j
        if (nrbondsa(i) == 5) then
!
!  Too many bonds - eliminate the longest bond
!
          i1 = hblist(i, 1)
          sum = 0.d0
          l = 0
          do k = 1, 5
            sum1 = distance(i1, bondlist(k,1))
            take = (l == 0)
            if (.not. take) take = hb_farther(i1, bondlist(k,1), bondlist(l,1))
            if (take) then
              sum = sum1
              l = k
            end if
          end do
          do k = l, 4
            bondlist(k,1) = bondlist(k + 1,1)
          end do
          nrbondsa(i) = 4
        end if
      end if
    end do
    call nbr_range(hblist(i, 5), m0, m1)
    do m = m0, m1
      j = nbr_atom(m)
      if (hblist(i, 5) /= j .and. hb_bonded(j, hblist(i, 5), covrad)) then
!
!  Atom j is covalently bonded to atom hblist(i,5) (either the H bond donor or accepter)
!
        nrbondsb(i) = nrbondsb(i) + 1
        bondlist(nrbondsb(i), 2) = j
        if (nrbondsb(i) == 5) then
!
!  Too many bonds - eliminate the longest bond
!
          i1 = hblist(i, 5)
          sum = 0.d0
          l = 0
          do k = 1, 5
            sum1 = distance(i1, bondlist(k,2))
            take = (l == 0)
            if (.not. take) take = hb_farther(i1, bondlist(k,2), bondlist(l,2))
            if (take) then
              sum = sum1
              l = k
            end if
          end do
          do k = l, 4
            bondlist(k,2) = bondlist(k + 1,2)
          end do
          nrbondsb(i) = 4
        end if
      end if
    end do
! check for 1-3 and 1-4 case - very seldom needed,  but ...
!
!  Is an atom, attached to hblist(i,1) equal to atom hblist(i,5)
!  That is, are the donor and accepter atoms the same.
!
    do j = 1, nrbondsa(i)
      if (bondlist(j, 1) == hblist(i, 5)) hblist(i, 10) = -666     !  1-3
      do k = 1, nrbondsb(i)
!
!  Is an atom, attached to hblist(i,1) equal to atom attached to hblist(i,5)
!  and not the hydrogen atom
!  That is, are both donor and accepter atoms attached to the same atom, other than the hydrogen
!
        if (bondlist(j, 1) == bondlist(k, 2) .and. bondlist(k, 2) /= hblist(i,9)) hblist(i, 10) = -666 !  1-4
      end do
    end do
    if (hblist(i, 10) == -666) cycle
! hbs1 part
    hbs1_ok = .true.
    if (nrbondsa(i) == 3 .or. nrbondsa(i) == 4) then
      old_dist = -1
      do k = 1, nrbondsa(i)
        xh_dist = distance(bondlist(k, 1), hblist(i, 9))
        if (farther(bondlist(k, 1), hblist(i, 2), old_dist)) then
          old_dist = xh_dist
          hblist(i, 2) = bondlist(k, 1)
        end if
      end do
      old_dist = -1
      do k = 1, nrbondsa(i)
        xh_dist = distance(bondlist(k, 1), hblist(i, 9))
        if (bondlist(k, 1) /= hblist(i, 2)) then
          if (farther(bondlist(k, 1), hblist(i, 3), old_dist)) then
            old_dist = xh_dist
            hblist(i, 3) = bondlist(k, 1)
          end if
        end if
      end do
      old_dist = -1
      do k = 1, nrbondsa(i)
        xh_dist = distance(bondlist(k, 1), hblist(i, 9))
        if (bondlist(k, 1) /= hblist(i, 2) .and. bondlist(k, 1) /= hblist(i, 3)) then
          if (farther(bondlist(k, 1), hblist(i, 4), old_dist)) then
            old_dist = xh_dist
            hblist(i, 4) = bondlist(k, 1)
          end if
        end if
      end do    ! possible forth atom should be h
    else if (nrbondsa(i) == 2) then
      old_dist = -1
      do k = 1, nrbondsa(i)
        xh_dist = distance(bondlist(k, 1), hblist(i, 9))
        if (farther(bondlist(k, 1), hblist(i, 2), old_dist)) then
          old_dist = xh_dist
          hblist(i, 2) = bondlist(k, 1)
        end if
      end do
      do k = 1, nrbondsa(i)
        if (bondlist(k, 1) /= hblist(i, 2)) then
          hblist(i, 3) = bondlist(k, 1)
        end if
      end do
      if (hb_bonded(hblist(i, 1), hblist(i, 9), covrad)) then ! not needed
          hblist(i, 4) = hblist(i, 9)
      else
          hblist(i, 4) = hblist(i, 1)
      end if
    else if (nrbondsa(i) == 1) then
      hblist(i, 2) = bondlist(1, 1)
! need bonds on first bonded atom here
      nrbondsc = 0
      call nbr_range(hblist(i, 2), m0, m1)
      do m = m0, m1
        k = nbr_atom(m)
        if (hblist(i, 2) /= k .and. hb_bonded(k, hblist(i, 2), covrad)) then
          nrbondsc = nrbondsc + 1
          bondlist(nrbondsc, 3) = k
        end if
      end do
      old_dist = -1
      do k = 1, nrbondsc
        xh_dist = distance(bondlist(k, 3), hblist(i, 9))
        if (farther(bondlist(k, 3), hblist(i, 3), old_dist)) then
          old_dist = xh_dist
          hblist(i, 3) = bondlist(k, 3)
        end if
      end do
      if (hb_bonded(hblist(i, 1), hblist(i, 9), covrad)) then ! not needed
          hblist(i, 4) = hblist(i, 9)
      else
          hblist(i, 4) = hblist(i, 1)
      end if
    else if (nrbondsa(i) == 0) then
      if (hb_bonded(hblist(i, 1), hblist(i, 9), covrad)) then ! not needed
        hblist(i, 2) = hblist(i, 9)
        hblist(i, 3) = hblist(i, 9)
        hblist(i, 4) = hblist(i, 9)
      else
        hblist(i, 2) = hblist(i, 1)
        hblist(i, 3) = hblist(i, 1)
        hblist(i, 4) = hblist(i, 1)
      end if
    else
      hbs1_ok = .false.
    end if
! hbs2 part
    hbs2_ok = .true.
    if (nrbondsb(i) == 3 .or. nrbondsb(i) == 4) then
      old_dist = -1
      do k = 1, nrbondsb(i)
        xh_dist = distance(bondlist(k, 2), hblist(i, 9))
        if (farther(bondlist(k, 2), hblist(i, 6), old_dist)) then
          old_dist = xh_dist
          hblist(i, 6) = bondlist(k, 2)
        end if
      end do
      old_dist = -1
      do k = 1, nrbondsb(i)
        xh_dist = distance(bondlist(k, 2), hblist(i, 9))
        if (bondlist(k, 2) /= hblist(i, 6)) then
          if (farther(bondlist(k, 2), hblist(i, 7), old_dist)) then
            old_dist = xh_dist
            hblist(i, 7) = bondlist(k, 2)
          end if
        end if
      end do
      old_dist = -1
      do k = 1, nrbondsb(i)
        xh_dist = distance(bondlist(k, 2), hblist(i, 9))
        if (bondlist(k, 2) /= hblist(i, 6) .and. bondlist(k, 2) /= hblist(i, 7)) then
          if (farther(bondlist(k, 2), hblist(i, 8), old_dist)) then
            old_dist = xh_dist
            hblist(i, 8) = bondlist(k, 2)
          end if
        end if
      end do      ! possible forth atom should be h
    else if (nrbondsb(i) == 2) then
      old_dist = -1
      do k = 1, nrbondsb(i)
        xh_dist = distance(bondlist(k, 2), hblist(i, 9))
        if (farther(bondlist(k, 2), hblist(i, 6), old_dist)) then
          old_dist = xh_dist
          hblist(i, 6) = bondlist(k, 2)
        end if
      end do
      do k = 1, nrbondsb(i)
        if (bondlist(k, 2) /= hblist(i, 6)) then
          hblist(i, 7) = bondlist(k, 2)
        end if
      end do
      if (hb_bonded(hblist(i, 5), hblist(i, 9), covrad)) then ! not needed
          hblist(i, 8) = hblist(i, 9)
      else
          hblist(i, 8) = hblist(i, 5)
      end if
    else if (nrbondsb(i) == 1) then
      hblist(i, 6) = bondlist(1, 2)
! need bonds on first bonded atom here
      nrbondsc = 0
      call nbr_range(hblist(i, 6), m0, m1)
      do m = m0, m1
        k = nbr_atom(m)
!
! Check only H, N, and DO DO NOT USE!
!
      !   select case (nat(k))
      !   case (1, 7, 8)
          if (hblist(i, 6) /= k .and. hb_bonded(k, hblist(i, 6), covrad)) then
            nrbondsc = nrbondsc + 1
            bondlist(nrbondsc, 3) = k
          end if
      !  end select
      end do
      old_dist = -1
      do k = 1, nrbondsc
        xh_dist = distance(bondlist(k, 3), hblist(i, 9))
        if (farther(bondlist(k, 3), hblist(i, 7), old_dist)) then
          old_dist = xh_dist
          hblist(i, 7) = bondlist(k, 3)
        end if
      end do
      if (hb_bonded(hblist(i, 5), hblist(i, 9), covrad)) then ! not needed
          hblist(i, 8) = hblist(i, 9)
      else
          hblist(i, 8) = hblist(i, 5)
      end if
    else if (nrbondsb(i) == 0) then
      if (hb_bonded(hblist(i, 5), hblist(i, 9), covrad)) then ! not needed
          hblist(i, 6) = hblist(i, 9)
          hblist(i, 7) = hblist(i, 9)
          hblist(i, 8) = hblist(i, 9)
      else
          hblist(i, 6) = hblist(i, 5)
          hblist(i, 7) = hblist(i, 5)
          hblist(i, 8) = hblist(i, 5)
      end if
    else
      hbs2_ok = .false.
    end if
  end do
! check for problems
  if ( .not. hbs1_ok .or. .not. hbs2_ok ) then
!
!  No hydrogen bonds found
!
    l_h_bonds = .false.
  end if
  contains
    logical function farther(a, b, b_dist)
!
!  a farther from the H of entry i than b, the farthest so far (b_dist < 0: none yet); hb_farther switches it.
!  EH_plus_blend (hb_slot_orders) mixes the orders of the neighbours kept, so there the two outcomes give the
!  same energy; what it does not cover is which atoms are kept: the third of four neighbours, the neighbour of
!  an only neighbour.  All comparisons are switched, so that the energy is continuous whichever tie comes first.
!
      implicit none
      integer, intent(in) :: a, b
      double precision, intent(in) :: b_dist
      if (b_dist < 0.d0) then
        farther = .true.
      else
        farther = hb_farther(hblist(i, 9), a, b)
      end if
    end function farther
    subroutine nbr_range(atom, first, last)
!
!  Index range to scan for atoms bonded to "atom": the neighbour list of "atom"
!  when available, otherwise all atoms.
!
      implicit none
      integer, intent(in) :: atom
      integer, intent(out) :: first, last
      integer :: jj, n
      cur_atom = 0
      if (use_nbr .and. atom >= 1 .and. atom <= numat) then
        first = hb_nbr_start(atom)
        last = hb_nbr_start(atom + 1) - 1
      else if (allocated(nbc) .and. atom >= 1 .and. atom <= numat) then
        if (nbc(atom) == -1) then
          n = 0
          do jj = 1, numat
            if (jj == atom) cycle
            if (distance(jj, atom) < bonding(jj, atom, covrad)) then
              n = n + 1
              if (n <= max_bc) bc(n, atom) = jj
            end if
          end do
          nbc(atom) = n
          if (n > max_bc) nbc(atom) = -2
        end if
        if (nbc(atom) >= 0) then
          cur_atom = atom
          first = 1
          last = nbc(atom)
        else
          first = 1
          last = numat
        end if
      else
        first = 1
        last = numat
      end if
    end subroutine nbr_range
    integer function nbr_atom(m)
      implicit none
      integer, intent(in) :: m
      if (use_nbr) then
        nbr_atom = hb_nbr_list(m)
      else if (cur_atom > 0) then
        nbr_atom = bc(m, cur_atom)
      else
        nbr_atom = m
      end if
    end function nbr_atom
end subroutine setup_DH_Plus
  subroutine hbs_expand(nrpairs, covrad)
!
!  HB-SMOOTH (hb_smooth_C): each candidate X-H...Y of all_h_bonds is set up by setup_DH_Plus once for every
!  combination of the bonded pairs within hbs_width of their cut-off that it meets (hb_bonded records them
!  as bonded the first time; then the last bonded one is turned to not bonded and the later ones forgotten,
!  until none is bonded: all the branches of the decisions), giving the entries hbs_list.
!
  use common_arrays_C, only: hblist
  use hb_smooth_C, only : hbs_nm, hbs_mc, hbs_n, hbs_store
  implicit none
  integer, intent(in) :: nrpairs
  double precision, intent(in) :: covrad(94)
  integer :: c, p, nra(1), nrb(1)
  integer, allocatable :: cand(:,:)
  logical :: ok
  allocate (cand(3, max(1, nrpairs)))
  do c = 1, nrpairs
    cand(:, c) = (/hblist(c, 1), hblist(c, 9), hblist(c, 5)/)
  end do
  hbs_n = 0
  do c = 1, nrpairs
    hbs_nm = 0
    do
      hblist(1, :) = 0
      hblist(1, 1) = cand(1, c)
      hblist(1, 9) = cand(2, c)
      hblist(1, 5) = cand(3, c)
      ok = .true.
      call setup_DH_Plus(1, nra, nrb, ok, covrad)
      call hbs_store(hblist(1, :), nra(1), nrb(1), c)
      p = hbs_nm
      do while (p >= 1)
        if (hbs_mc(p)) exit
        p = p - 1
      end do
      if (p == 0) exit
      hbs_mc(p) = .false.
      hbs_nm = p
    end do
  end do
  end subroutine hbs_expand
