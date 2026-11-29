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

module hb_smooth_C
!
!  HB-SMOOTH, the bonds of the PM7 / PM6-DH+ corrections.  Both corrections decide from the interatomic
!  distances which atoms are bonded, at hard cut-offs, so their energies have steps where a bond forms or
!  breaks (a proton moving between O and N, an O attacking a carbonyl C):
!
!  - the H-bond correction keeps an H bond X-H...Y only while X-H < 1.4 A (RAH) and, of X-H...Y and Y-H...X,
!    only the one whose X comes first in the atom list (find_H__Y_bonds); it counts the atoms bonded to X
!    and to Y, which set the angles and torsions of the energy (setup_DH_Plus), as those nearer than the sum
!    of their covalent radii times 4/3 (N-H 1.373, O-H 1.267, C-O 1.840 A).  In trypsin-BPTI the energy
!    stepped by 0.32 kcal/mol when the proton of Ser195 crossed 1.373 A from NE2 of His57;
!    The atoms that set the angles and torsions are chosen among those by their distances from H (the
!    farthest first; for an acceptor with one bond, the farthest of the atoms bonded to that one).  The
!    angular part of HB-SMOOTH mixes the orders of the atoms kept (hb_slot_orders), not which atoms are kept,
!    so the energy still stepped where two of these distances became equal: 0.05 kcal/mol in trypsin-BPTI,
!    HB3 and the link atom of Ser195 CB at 4.512 A from the amide H of Lys15 (H...OG of Ser195);
!  - the dispersion gives a carbon the C6 of an sp3 carbon when it has four bonds (nbonds, set_up_dentate),
!    and nbonds is updated every ten gradients (deriv), so in a QM/MM session the energy of a structure
!    depended on when the last update was: 0.19-0.21 kcal/mol for the carbonyl C of Lys15 attacked by Ser195.
!
!  With HB-SMOOTH each of these decisions is switched over hbs_width on either side of its cut-off by
!  S(r) = 1 - (10x**3 - 15x**4 + 6x**5), x = (r - cut + hbs_width)/(2 hbs_width) in [0, 1]: an H bond weighs
!  S(X-H) at RAH (and its reverse Y-H...X, when Y comes first, takes 1 - S(Y-H) of it); an entry of
!  setup_DH_Plus with a bonded pair within hbs_width of its cut-off, or two distances from H within hbs_width
!  of each other, is made once with each outcome, the two weighted S and 1 - S (hb_bonded, hb_farther,
!  Hydrogen_bond_corrections); the dispersion counts the bonds
!  of each carbon from the current geometry with the same switch (set_up_dentate's cut-offs) and mixes the
!  two C6 (PM6_DH_Dispersion).  Beyond hbs_width from every cut-off nothing changes.  Isolated systems only
!  (id = 0); MOPAC_HB_SMOOTH_BONDS=0 keeps only the angular part of HB-SMOOTH.
!
  implicit none
  double precision, parameter :: hbs_width = 0.05d0
  logical :: hbs_on = .false.
!
!  Decisions met while one H-bond entry is set up: the pair (hbs_mx, hbs_my) bonded or not (hb_bonded,
!  hbs_mz = 0), or hbs_my farther from hbs_mx than hbs_mz or not (hb_farther, hbs_my < hbs_mz)
!
  integer, parameter :: hbs_max_marg = 10
  integer :: hbs_nm = 0, hbs_mx(hbs_max_marg), hbs_my(hbs_max_marg), hbs_mz(hbs_max_marg)
  logical :: hbs_mc(hbs_max_marg)
  double precision :: hbs_covrad(94)
!
!  The H-bond entries: hbs_list(e, 1:10) as hblist, the decisions of each, the candidate it came from
!
  integer :: hbs_n = 0, hbs_size = 0
  integer, allocatable :: hbs_list(:,:), hbs_nra(:), hbs_nrb(:), hbs_nmarg(:), hbs_marg(:,:,:), hbs_cand(:)
  logical, allocatable :: hbs_choice(:,:)
!
!  Dispersion: weight of "carbon with four bonds", for PM6_DH_Disp
!
  logical :: disp_smooth = .false.
  double precision, allocatable :: disp_wsp3(:)
contains
  logical function hbs_bonds_enabled()
    character(len=8) :: v
    integer :: n, st
    call get_environment_variable('MOPAC_HB_SMOOTH_BONDS', v, length=n, status=st)
    hbs_bonds_enabled = .not. (st == 0 .and. n > 0 .and. index('0 F FALSE N NO OFF', trim(adjustl(v))) /= 0)
  end function hbs_bonds_enabled

  double precision function hbs_switch(r, cut)
!   1 below cut - hbs_width, 0 beyond cut + hbs_width
    double precision, intent(in) :: r, cut
    double precision :: x
    x = (r - cut + hbs_width)/(2.d0*hbs_width)
    if (x <= 0.d0) then
      hbs_switch = 1.d0
    else if (x >= 1.d0) then
      hbs_switch = 0.d0
    else
      hbs_switch = 1.d0 - x**3*(10.d0 - 15.d0*x + 6.d0*x**2)
    end if
  end function hbs_switch

  double precision function hbs_dswitch(r, cut)
!   d hbs_switch / dr
    double precision, intent(in) :: r, cut
    double precision :: x
    x = (r - cut + hbs_width)/(2.d0*hbs_width)
    if (x <= 0.d0 .or. x >= 1.d0) then
      hbs_dswitch = 0.d0
    else
      hbs_dswitch = -30.d0*x**2*(1.d0 - x)**2/(2.d0*hbs_width)
    end if
  end function hbs_dswitch

  logical function hb_bonded(x, y, covrad)
!
!  "x and y are bonded" for setup_DH_Plus: distance < sum of the scaled covalent radii.  With hbs_on, a pair
!  within hbs_width of that sum is a decision of the entry being set up: the one recorded for it, or, met for
!  the first time, recorded as bonded (Hydrogen_bond_corrections then sets the entry up again with it not).
!
    integer, intent(in) :: x, y
    double precision, intent(in) :: covrad(94)
    double precision :: r, b
    integer :: i, j, k
    double precision, external :: distance, bonding
    r = distance(x, y)
    b = bonding(x, y, covrad)
    hb_bonded = (r < b)
    if (.not. hbs_on) return
    if (abs(r - b) >= hbs_width) return
    i = min(x, y)
    j = max(x, y)
    do k = 1, hbs_nm
      if (hbs_mx(k) == i .and. hbs_my(k) == j .and. hbs_mz(k) == 0) then
        hb_bonded = hbs_mc(k)
        return
      end if
    end do
    if (hbs_nm == hbs_max_marg) return
    hbs_nm = hbs_nm + 1
    hbs_mx(hbs_nm) = i
    hbs_my(hbs_nm) = j
    hbs_mz(hbs_nm) = 0
    hbs_mc(hbs_nm) = .true.
    hb_bonded = .true.
  end function hb_bonded

  logical function hb_farther(h, a, b)
!
!  "a is farther from h than b" for setup_DH_Plus, which picks the atoms of the angles and torsions that way.
!  With hbs_on, two distances within hbs_width of each other are a decision of the entry being set up, as in
!  hb_bonded (recorded with the lower-numbered atom of a and b in hbs_my).
!
    integer, intent(in) :: h, a, b
    double precision :: ra, rb
    integer :: k, lo, hi
    double precision, external :: distance
    ra = distance(h, a)
    rb = distance(h, b)
    hb_farther = (ra > rb)
    if (.not. hbs_on .or. a == b) return
    if (abs(ra - rb) >= hbs_width) return
    lo = min(a, b)
    hi = max(a, b)
    do k = 1, hbs_nm
      if (hbs_mx(k) == h .and. hbs_my(k) == lo .and. hbs_mz(k) == hi) then
        hb_farther = (hbs_mc(k) .eqv. (a == lo))
        return
      end if
    end do
    if (hbs_nm == hbs_max_marg) return
    hbs_nm = hbs_nm + 1
    hbs_mx(hbs_nm) = h
    hbs_my(hbs_nm) = lo
    hbs_mz(hbs_nm) = hi
    hbs_mc(hbs_nm) = .true.
    hb_farther = (a == lo)
  end function hb_farther

  double precision function hbs_weight(e, rah)
!   weight of H-bond entry e at the current geometry
    integer, intent(in) :: e
    double precision, intent(in) :: rah
    integer :: k, x, y
    double precision :: s
    double precision, external :: distance, bonding
    x = hbs_list(e, 1)
    y = hbs_list(e, 5)
    hbs_weight = hbs_switch(distance(x, hbs_list(e, 9)), rah)
    if (y < x) hbs_weight = hbs_weight*(1.d0 - hbs_switch(distance(y, hbs_list(e, 9)), rah))
    do k = 1, hbs_nmarg(e)
      if (hbs_marg(3, k, e) == 0) then
        s = hbs_switch(distance(hbs_marg(1, k, e), hbs_marg(2, k, e)), &
          bonding(hbs_marg(1, k, e), hbs_marg(2, k, e), hbs_covrad))
      else
!   hbs_marg(2) farther from hbs_marg(1) than hbs_marg(3)
        s = hbs_switch(distance(hbs_marg(1, k, e), hbs_marg(3, k, e)) - distance(hbs_marg(1, k, e), hbs_marg(2, k, e)), &
          0.d0)
      end if
      if (hbs_choice(k, e)) then
        hbs_weight = hbs_weight*s
      else
        hbs_weight = hbs_weight*(1.d0 - s)
      end if
    end do
  end function hbs_weight

  subroutine hbs_store(row, nra, nrb, cand)
!   append an H-bond entry: the hblist row just set up and the decisions recorded for it
    integer, intent(in) :: row(10), nra, nrb, cand
    integer, allocatable :: t2(:,:), t1(:), t3(:,:,:)
    logical, allocatable :: tl(:,:)
    integer :: n
    if (hbs_n == hbs_size) then
      n = max(64, 2*hbs_size)
      allocate (t2(n, 10))
      if (hbs_size > 0) t2(1:hbs_size, :) = hbs_list(1:hbs_size, :)
      call move_alloc(t2, hbs_list)
      allocate (t1(n))
      if (hbs_size > 0) t1(1:hbs_size) = hbs_nra(1:hbs_size)
      call move_alloc(t1, hbs_nra)
      allocate (t1(n))
      if (hbs_size > 0) t1(1:hbs_size) = hbs_nrb(1:hbs_size)
      call move_alloc(t1, hbs_nrb)
      allocate (t1(n))
      if (hbs_size > 0) t1(1:hbs_size) = hbs_nmarg(1:hbs_size)
      call move_alloc(t1, hbs_nmarg)
      allocate (t1(n))
      if (hbs_size > 0) t1(1:hbs_size) = hbs_cand(1:hbs_size)
      call move_alloc(t1, hbs_cand)
      allocate (t3(3, hbs_max_marg, n))
      if (hbs_size > 0) t3(:, :, 1:hbs_size) = hbs_marg(:, :, 1:hbs_size)
      call move_alloc(t3, hbs_marg)
      allocate (tl(hbs_max_marg, n))
      if (hbs_size > 0) tl(:, 1:hbs_size) = hbs_choice(:, 1:hbs_size)
      call move_alloc(tl, hbs_choice)
      hbs_size = n
    end if
    hbs_n = hbs_n + 1
    hbs_list(hbs_n, :) = row
    hbs_nra(hbs_n) = nra
    hbs_nrb(hbs_n) = nrb
    hbs_cand(hbs_n) = cand
    hbs_nmarg(hbs_n) = hbs_nm
    hbs_marg(1, 1:hbs_nm, hbs_n) = hbs_mx(1:hbs_nm)
    hbs_marg(2, 1:hbs_nm, hbs_n) = hbs_my(1:hbs_nm)
    hbs_marg(3, 1:hbs_nm, hbs_n) = hbs_mz(1:hbs_nm)
    hbs_choice(1:hbs_nm, hbs_n) = hbs_mc(1:hbs_nm)
  end subroutine hbs_store
end module hb_smooth_C
