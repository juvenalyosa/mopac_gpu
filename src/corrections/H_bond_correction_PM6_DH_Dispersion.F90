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

double precision function PM6_DH_Dispersion(l_grad)
  use molkst_C, only : numat, E_disp, id, method_PM7, keywrd, pdb_label
  use common_arrays_C, only: coord, dxyz, nat, nbonds, txtatm
  use chanel_C, only : iw
  use mozyme_section_timers, only : mozyme_section_timer_begin, mozyme_section_timer_end
  use mozyme_gpu_gradient, only : mozyme_gpu_disp_enabled, mozyme_gpu_disp_check_enabled
  use hb_smooth_C, only : disp_smooth, disp_wsp3, hbs_switch, hbs_dswitch, hbs_bonds_enabled
  use atomradii_C, only : radius, atom_radius_covalent
  use mozyme_C, only : tyres
#ifdef GPU
  use iso_c_binding, only : c_int, c_double
#endif
  implicit none
  logical, intent (in) :: l_grad
  double precision, external :: PM6_DH_Disp
  double precision :: sum, sum1, sum2, delta = 1.d-5
  integer :: i, k
  double precision, allocatable :: dwdcn(:), rad(:)
#ifdef GPU
  interface
    function mopac_cuda_dh_dispersion(numat_c, nat_c, nbonds_c, coord_c, pm7_c, lgrad_c, e_c, dxyz_c, ms_c) &
        bind(C, name='mopac_cuda_dh_dispersion') result(rc)
      use iso_c_binding, only : c_int, c_double
      integer(c_int), value :: numat_c, pm7_c, lgrad_c
      integer(c_int) :: nat_c(*), nbonds_c(*)
      real(c_double) :: coord_c(*), dxyz_c(*)
      real(c_double) :: e_c, ms_c
      integer(c_int) :: rc
    end function mopac_cuda_dh_dispersion
  end interface
  integer(c_int), allocatable :: nat_c(:), nbonds_c(:)
  integer(c_int) :: rc
  real(c_double) :: e_c, ms_c
  double precision, allocatable :: dxyz_ref(:)
  double precision :: timer, gmax, e_ref
  logical :: check
#endif
!
!  HB-SMOOTH (hb_smooth_C): the carbon types from the current geometry, switched (sp3_weights)
!
  disp_smooth = id == 0 .and. index(keywrd, " HB-SMOOTH") /= 0 .and. hbs_bonds_enabled()
  if (disp_smooth) call sp3_weights()
#ifdef GPU
  !
  !  GPU path (non-periodic): energy and analytic gradient on the device.
  !
  if (id == 0 .and. .not. disp_smooth .and. mozyme_gpu_disp_enabled()) then
    check = mozyme_gpu_disp_check_enabled()
    allocate(nat_c(numat), nbonds_c(numat))
    nat_c = int(nat(1:numat), kind=c_int)
    nbonds_c = int(nbonds(1:numat), kind=c_int)
    if (check .and. l_grad) then
      allocate(dxyz_ref(3*numat))
      dxyz_ref(1:3*numat) = dxyz(1:3*numat)
    end if
    e_c = 0.d0
    ms_c = 0.d0
    call mozyme_section_timer_begin('disp_gpu', timer)
    rc = mopac_cuda_dh_dispersion(int(numat, kind=c_int), nat_c, nbonds_c, coord, &
      merge(1_c_int, 0_c_int, method_PM7), merge(1_c_int, 0_c_int, l_grad), e_c, dxyz, ms_c)
    call mozyme_section_timer_end('disp_gpu', timer)
    deallocate(nat_c, nbonds_c)
    if (rc == 0) then
      if (check) then
        e_ref = PM6_DH_Disp(0, numat)
        gmax = 0.d0
        if (l_grad) then
          call cpu_fd_gradient(dxyz_ref)
          gmax = maxval(abs(dxyz(1:3*numat) - dxyz_ref(1:3*numat)))
        end if
        write (iw, '(1x,a,f14.6,a,f14.6,a,es12.4,a,es12.4,a,f10.3)') '[MOZYME GPU disp] check E_gpu=', e_c, &
          ' E_cpu=', e_ref, ' dE=', e_c - e_ref, ' max_abs_dgrad=', gmax, ' ms=', ms_c
        call flush(iw)
      end if
      if (allocated(dxyz_ref)) deallocate(dxyz_ref)
      E_disp = e_c
      PM6_DH_Dispersion = E_disp
      return
    end if
    if (allocated(dxyz_ref)) deallocate(dxyz_ref)
  end if
#endif
  if (id /= 0 .and. l_grad) then
!
!  Solids: analytic gradient, added on to the per-image entries of dxyz (see PM6_DH_Disp)
!
    E_disp = PM6_DH_Disp(-1, numat)
    PM6_DH_Dispersion = E_disp
    return
  end if
  E_disp = PM6_DH_Disp(0, numat)
  PM6_DH_Dispersion = E_disp
  if (l_grad) call cpu_fd_gradient(dxyz)
  if (l_grad .and. disp_smooth) call sp3_weight_gradient(dxyz)
  return

contains

  ! HB-SMOOTH: disp_wsp3(i), the weight of the sp3 C6 of carbon i, from its number of bonds counted with the
  ! cut-offs of set_up_dentate, each bond switched over hbs_width (hbs_switch): n = 4 gives 1, n <= 3 or
  ! n >= 5 gives 0, in between 10t**3 - 15t**4 + 6t**5 of the distance t to 3 or 5.  dwdcn: d disp_wsp3 / dn.
  subroutine sp3_weights()
    implicit none
    integer :: j
    double precision :: cn, t
    if (allocated(disp_wsp3)) then
      if (size(disp_wsp3) < numat) deallocate (disp_wsp3)
    end if
    if (.not. allocated(disp_wsp3)) allocate (disp_wsp3(numat))
    if (allocated(dwdcn)) deallocate (dwdcn)
    allocate (dwdcn(numat), rad(numat))
    if (allocated(radius)) then
      if (size(radius) >= numat) then
        rad = radius(1:numat)
      else
        call extvdw_for_MOZYME (rad, atom_radius_covalent)
      end if
    else
      call extvdw_for_MOZYME (rad, atom_radius_covalent)
    end if
    disp_wsp3 = 0.d0
    dwdcn = 0.d0
    do i = 1, numat
      if (nat(i) /= 6) cycle
      cn = 0.d0
      do j = 1, numat
        if (j /= i) cn = cn + hbs_switch(dist(i, j), bond_cut(i, j))
      end do
      if (cn > 3.d0 .and. cn < 5.d0) then
        t = 1.d0 - abs(cn - 4.d0)
        disp_wsp3(i) = t**3*(10.d0 - 15.d0*t + 6.d0*t**2)
        dwdcn(i) = sign(30.d0*t**2*(1.d0 - t)**2, 4.d0 - cn)
      end if
    end do
  end subroutine sp3_weights

  ! HB-SMOOTH: the gradient of the dispersion through disp_wsp3 (cpu_fd_gradient keeps the weights fixed):
  ! dE/dw of each carbon with a bond being switched, by central differences of its pair energies, times
  ! dw/dn dn/dr
  subroutine sp3_weight_gradient(g)
    implicit none
    double precision, intent(inout) :: g(*)
    integer :: j
    double precision :: w0, dedw, r, ds, fac
    do i = 1, numat
      if (dwdcn(i) == 0.d0) cycle
      w0 = disp_wsp3(i)
      disp_wsp3(i) = w0 + 1.d-3
      dedw = PM6_DH_Disp(i, 1)
      disp_wsp3(i) = w0 - 1.d-3
      dedw = (dedw - PM6_DH_Disp(i, 1))/2.d-3
      disp_wsp3(i) = w0
      do j = 1, numat
        if (j == i) cycle
        r = dist(i, j)
        ds = hbs_dswitch(r, bond_cut(i, j))
        if (ds == 0.d0) cycle
        fac = dedw*dwdcn(i)*ds/r
        do k = 1, 3
          g(3*(j - 1) + k) = g(3*(j - 1) + k) + fac*(coord(k, j) - coord(k, i))
          g(3*(i - 1) + k) = g(3*(i - 1) + k) - fac*(coord(k, j) - coord(k, i))
        end do
      end do
    end do
  end subroutine sp3_weight_gradient

  double precision function dist(a, b)
    implicit none
    integer, intent(in) :: a, b
    dist = sqrt((coord(1, a) - coord(1, b))**2 + (coord(2, a) - coord(2, b))**2 + (coord(3, a) - coord(3, b))**2)
  end function dist

  ! the distance below which set_up_dentate counts a and b as bonded
  double precision function bond_cut(a, b)
    implicit none
    integer, intent(in) :: a, b
    integer :: il, iu, m
    double precision :: safety
    il = min(nat(a), nat(b))
    iu = max(nat(a), nat(b))
    safety = 1.1d0
    select case (il)
      case (1)
        if (iu == 6) safety = 1.25d0
      case (5)
        if (iu == 7) safety = 1.0d0
      case (6)
        if (iu < 8) safety = 1.2d0
      case (16)
        if (iu == 16) safety = 1.2d0
    end select
    if (pdb_label) then
      if (il /= 1 .and. iu /= 1 .and. txtatm(a)(18:27) == txtatm(b)(18:27)) then
        do m = 1, 20
          if (txtatm(a)(18:20) == tyres(m)) exit
        end do
        if (m < 21) safety = safety*1.05d0
      end if
    end if
    bond_cut = safety*(rad(a) + rad(b))
  end function bond_cut

  ! Numerical gradient of the dispersion energy (forward difference, one
  ! O(numat) sweep per displaced coordinate), added on to g(3*numat).
  subroutine cpu_fd_gradient(g)
    implicit none
    double precision, intent(inout) :: g(*)
    do k = 1, numat
      sum2 = PM6_DH_Disp(k, 1)
      do i = 1, 3
        coord(i,k) = coord(i,k) + delta
        sum = PM6_DH_Disp(k, 1)
        sum1 = (sum2 - sum)/delta
        if (Abs(sum1) < 50.d0) then
          g((k - 1)*3 + i) = g((k - 1)*3 + i) - sum1
        end if
        coord(i,k) = coord(i,k) - delta
      end do
    end do
  end subroutine cpu_fd_gradient
end function PM6_DH_Dispersion

double precision function PM6_DH_Disp(set_a, nsa)
!
!  set_a = -1 (solids, nsa = numat): also add the analytic gradient to dxyz.  dxyz holds one
!  entry per atom and image cell, as dcart lays it out: atom i in the central cell, atom j in
!  cell (i1, j1, k1).  The finite-difference gradient of PM6_DH_Dispersion put the derivative of
!  atom k at entry k, which in a solid belongs to another atom, and gave no translation-vector term.
!
!  Based on materials provided by Jan Rezak, as described in:
!
!  "A Transferable H-bonding Correction For Semiempirical Quantum-Chemical Methods"
!  Martin Korth, Michal Pitonak, Jan Rezac and Pavel Hobza,
!
!  J Chem Theory and Computation 6:344-352 (2010)
!
  use common_arrays_C, only: nat, nbonds, tvec, coord, dxyz
  use molkst_C, only : Rij => Rab, method_PM7, numcal, line, id, l11, l21, l31, numat, &
    l1u, l2u, l3u, l123
  use hb_smooth_C, only : disp_smooth, disp_wsp3
  use chanel_C, only : iw
  use elemts_C, only : atom_names
  implicit none
  integer :: nsa
  integer :: set_a
  logical :: first_1 = .true., l_eles(110), first_2 = .true.
  double precision :: alpha = 20.d0, s = 1.04d0, cscale = 0.89d0, C6i, C6j, V_ab(3)
  integer :: ii, i, j, ni, nj, j_start, icalcn = 0, i1, j1, k1
  double precision :: C(86),R(86),N(86)
  double precision :: C6, R0, E_disp_tmp, damp, disp_limit = 6.5d0, sum, E_disp
  double precision :: f_lr, e_lr, dedr, g(3)
  integer :: icuc, kkkk, ka, kb
  logical :: l_grad
  logical, external :: connected
  save :: icalcn, first_1, first_2

! C6 parameters (J.nm^6/mol)
  data C/ &
    0.16D0, 0.084D0,0.00D0, 0.00D0, 5.79D0, 1.65D0, 1.11D0, 0.70D0,   &  !  H He Li Be  B  C  N  O
    0.57D0, 0.45D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 3.25D0, 5.79D0,   &  !  F Ne Na Mg Al Si  P  S
    5.97D0, 3.71D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Cl Ar  K Ca Sc Ti  V Cr
    0.00D0, 0.00D0, 0.04D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Mn Fe Co Ni Cu Zn Ga Ge
    0.00D0, 0.00D0,11.60D0, 4.47D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! As Se Br Kr Rb Sr  Y Zr
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Nb Mo Tc Ru Rh Pd Ag Cd
    0.00D0, 0.00D0, 0.00D0, 0.00D0,25.80D0,16.50D0, 0.00D0, 0.00D0,   &  ! In Sn Sb Te  I Xe Cs Ba
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! La Ce Pr Nd Pm Sm Eu Gd
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Tb Dy Ho Er Tm Yb Lu Hf
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Ta  W Re Os Ir Pt Au Hg
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0/                      ! Tl Pb Bi Po At Rn

! R0 parameters (pm)
  data R/ &
    156.d0,  140.d0,  000.d0,  000.d0,  180.d0,  170.d0,  155.d0,  152.d0,   &  !  H He Li Be  B  C  N  O
    147.d0,  154.d0,  000.d0,  000.d0,  000.d0,  000.d0,  180.d0,  180.d0,   &  !  F Ne Na Mg Al Si  P  S
    175.d0,  188.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,   &  ! Cl Ar  K Ca Sc Ti  V Cr
    000.d0,  000.d0,  140.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,   &  ! Mn Fe Co Ni Cu Zn Ga Ge
    000.d0,  000.d0,  185.d0,  202.d0,  000.d0,  000.d0,  000.d0,  000.d0,   &  ! As Se Br Kr Rb Sr  Y Zr
    000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,   &  ! Nb Mo Tc Ru Rh Pd Ag Cd
    000.d0,  000.d0,  000.d0,  000.d0,  198.d0,  216.d0,  000.d0,  000.d0,   &  ! In Sn Sb Te  I Xe Cs Ba
    000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,   &  ! La Ce Pr Nd Pm Sm Eu Gd
    000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,   &  ! Tb Dy Ho Er Tm Yb Lu Hf
    000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0,   &  ! Ta  W Re Os Ir Pt Au Hg
    000.d0,  000.d0,  000.d0,  000.d0,  000.d0,  000.d0/                        ! Tl Pb Bi Po At Rn

! Neff (electrons) - Slater-Kirkwood effective number of electrons
  data N/ &
    0.80D0, 1.42D0, 0.00D0, 0.00D0, 2.16D0, 2.50D0, 2.82D0, 3.15D0,   &  !  H He Li Be  B  C  N  O
    3.48D0, 3.81D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 4.50D0, 4.80D0,   &  !  F Ne Na Mg Al Si  P  S
    5.10D0, 5.40D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Cl Ar  K Ca Sc Ti  V Cr
    0.00D0, 0.00D0, 2.90D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Mn Fe Co Ni Cu Zn Ga Ge
    0.00D0, 0.00D0, 6.00D0, 6.30D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! As Se Br Kr Rb Sr  Y Zr
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Nb Mo Tc Ru Rh Pd Ag Cd
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 6.95D0, 7.25D0, 0.00D0, 0.00D0,   &  ! In Sn Sb Te  I Xe Cs Ba
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! La Ce Pr Nd Pm Sm Eu Gd
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Tb Dy Ho Er Tm Yb Lu Hf
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0,   &  ! Ta  W Re Os Ir Pt Au Hg
    0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0, 0.00D0/                      ! Tl Pb Bi Po At Rn
!
! dispersion energy
!
  E_disp = 0.d0
  if (method_PM7) then
    alpha  = 15.450118D0
    s      = 1.226593D0
    cscale = 2.286419D0
  else
    alpha  = 20.d0
    s      = 1.04d0
    cscale = 0.89d0
  end if
  l_eles = .true.
  l_grad = (set_a == -1)
  icuc = (l123 + 1)/2
  do ii = 1, nsa
    if (nsa == numat) then
      i = ii
    else
      i = set_a
    end if
    ni = nat(i)
    if (ni > 86) cycle
    if (R(ni) == 0.d0 .or. C(ni) == 0.d0 .or. N(ni) == 0.d0) then
      if (method_PM7) cycle
      if (icalcn /= numcal .and. l_eles(ni)) then
        l_eles(ni) = .false.
        line = atom_names(ni)
        do
          if (line(1:1) /= " ") exit
          line(1:) = line(2:)
        end do
        if (first_1) write(iw,'(///,6(a,/))') "          *********************************************", &
                                            "          *                                           *", &
                                            "          *                 WARNING                   *", &
                                            "          *                                           *", &
                                            "          *********************************************"
        if (first_2) write(iw,'(10x,a)') "Dispersion parameters missing for "//trim(line)
      end if
      first_1 = .false.
      cycle
    end if
    if (nsa == numat) then
      j_start = ii + 1
    else
      j_start = 1
    end if
    do j  = j_start, numat
      if (i == j) cycle
      nj = nat(j)
      if (nj > 86) cycle
      if (ni == 6) then
        if (disp_smooth) then
          C6i = 1.65d0 - 0.70d0*disp_wsp3(i)
        else if (nbonds(i) == 4) then
          C6i = 0.95d0
        else
          C6i = 1.65d0
        end if
      else
        C6i = C(ni)
      end if
      if (nj == 6) then
        if (disp_smooth) then
          C6j = 1.65d0 - 0.70d0*disp_wsp3(j)
        else if (nbonds(j) == 4) then
          C6j = 0.95d0
        else
          C6j = 1.65d0
        end if
      else
        C6j = C(nj)
      end if
      if (R(nj).eq.0.0.or.C(nj).eq.0.0 .or. N(nj).eq.0.0) cycle
      C6 = 2.d0*(C6i**2*C6j**2*N(ni)*N(nj))**(1.d0/3.d0)/((C6i*N(nj)**2)**(1.d0/3.d0) + &
        (C6j*N(ni)**2)**(1.d0/3.d0))
      R0 = (R(ni)**3+R(nj)**3)/(R(ni)**2+R(nj)**2) /1000.d0*2.d0    ! pm to nm
      if (connected(i, j, 100.d0**2)) then
        if (id == 0) then
! atomic distance Rij, in nm
! i-j dispersion energy
          Rij = Rij*0.1d0
          damp = 1.d0 / (1.d0 + exp(-alpha * (Rij/(s*R0) - 1.d0)))
          E_disp_tmp = C6/Rij**6*damp/(1000.d0*4.184d0)
          E_disp = E_disp - E_disp_tmp
        else
          sum = 0.d0
          do i1 = -l11, l11
            do j1 = -l21, l21
              do k1 = -l31, l31
                V_ab = coord(:,i) - coord(:,j) + tvec(:,1)*i1 + tvec(:,2)*j1 + tvec(:,3)*k1
                Rij = sqrt(V_ab(1)**2 + V_ab(2)**2 + V_ab(3)**2)*0.1d0
                if (Rij*10.d0 < disp_limit) then
                  damp = 1.d0 / (1.d0 + exp(-alpha * (Rij/(s*R0) - 1.d0)))
!
!  The damping function *(1.d0 - exp(-(Rij*10.d0 - disp_limit)**2)) is used in solids because the number
!  of atoms increases as Rij**2.  This makes long-range interactions (6 Angstroms to infinity) more important.
!  In molecules, there is no equivalent increase.
!
                  e_lr = exp(-(Rij*10.d0 - disp_limit)**2)
                  f_lr = 1.d0 - e_lr
                  E_disp_tmp = C6/Rij**6*damp/(1000.d0*4.184d0)*f_lr
                    sum = sum + E_disp_tmp
                  if (l_grad) then
!
!  d(E_disp_tmp)/dRij (Rij in nm), then the gradient of -cscale*E_disp_tmp in kcal/mol/Angstrom
!
                    dedr = E_disp_tmp*(-6.d0/Rij + alpha/(s*R0)*(1.d0 - damp)) + &
                      C6/Rij**6*damp/(1000.d0*4.184d0)*20.d0*(Rij*10.d0 - disp_limit)*e_lr
                    g = -cscale*dedr*0.01d0*V_ab/Rij
!  V_ab = r(i) - (r(j) - tvec*(i1, j1, k1)): the image of j is in cell (-i1, -j1, -k1)
                    kkkk = ((l1u - i1)*(2*l2u + 1) + l2u - j1)*(2*l3u + 1) + l3u - k1 + 1
                    ka = 3*(l123*(i - 1) + icuc - 1)
                    kb = 3*(l123*(j - 1) + kkkk - 1)
                    dxyz(ka + 1:ka + 3) = dxyz(ka + 1:ka + 3) + g
                    dxyz(kb + 1:kb + 3) = dxyz(kb + 1:kb + 3) - g
                  end if
                end if
              end do
            end do
          end do
          E_disp = E_disp - sum
        end if
      end if
    end do
  end do
  if (first_2 .and. .not. first_1) &
  write(iw,'(/,6(a,/))')   "          *********************************************", &
                            "          *                                           *", &
                            "          *              END OF WARNING               *", &
                            "          *                                           *", &
                            "          *********************************************"
  first_2 = .false.
  icalcn = numcal
  PM6_DH_Disp = E_disp*cscale
  return
end function PM6_DH_Disp
