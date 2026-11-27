C     subgreenk: the per-level kernel of subgreen/subfk without the sum over
C     wavenumber, for the matrix form of that sum (shakermaker/fk_matrix.py).
C
C     Same model set-up as subgreen (flip, hs, source, xmax, t0) and the same
C     frequency and wavenumber loops as subfk, but for every frequency j and
C     wavenumber i it stores the kernel u(3,3) in u(:,:,i,j) (zero for
C     i > nk(j)) instead of summing u*J(k x) over i. The Bessel table of subfk
C     (z = k*x, J0, J1, J2 for i = 1..nmax) is returned as well.
C
C     nkmax = 0: query only; returns par and info = nmax, jtop is par(9).
C     dosum = 1: spec also receives the spectra of subfk (sum over i, filter
C     and phase applied), for comparison.
C     par: 1 dw, 2 sigma (scaled as in subfk), 3 const, 4 wc, 5 taper step,
C     6 jc, 7 je, 8 flip, 9 jtop, 10 dk (scaled), 11 dt.
C     info: nmax (>= 0), or -1 when nkmax or jmax is too small.
      subroutine subgreenk(mb,src,rcv,stype,updn,d,a,b,rho,qa,qb,
     & dt,nfft,tb,nx,sigma,smth,pmin,pmax,dk,kc,taper,x,
     & xmaxin,fcutin,nkmax,jmax,dosum,
     & u,nk,tz,tj0,tj1,tj2,spec,t0,par,info)
      IMPLICIT NONE
      include 'constants.h'
      include 'model.h'
      integer i,j,l,ix,nx,nfft,nfft2,tb,smth,flip,n,nmax
      integer nkmax,jmax,dosum,info,wc,jc,je,jtop,nCom
      real dt,dk,sigma,hs,xmax,vs,taper,pmin,pmax,kc,xmaxin,fcutin
      real hsmin,hstot,tt0,k,omega,dw,const,z,aj0,aj1,aj2,phi,filter
      parameter(hsmin=0.05)
      real qa(mb),qb(mb),a(mb),b(mb),x(nx),t0(nx),par(11)
      integer nk(jmax)
      real tz(nx,nkmax),tj0(nx,nkmax),tj1(nx,nkmax),tj2(nx,nkmax)
      complex u(3,3,nkmax,jmax),spec(nx,9,jmax)
      complex w,att,nf,uk(3,3),ka_local(mb),kb_local(mb)

      nCom = 3 + 3*stype
c --- model set-up, as in subgreen
      flip = 1
      if ( rcv.GT.src ) then
         flip = -1
         src = mb - src + 2
         rcv = mb - rcv + 2
      endif
      hstot = 0.
      do i = 1, mb
         if (b(i).lt.epsilon) b(i) = epsilon
         mu(i) = rho(i)*b(i)*b(i)
         xi(i) = b(i)*b(i)/(a(i)*a(i))
         hstot = hstot + d(i)
      enddo
      if (flip.lt.0) then
         d(1:mb)=d(mb:1:-1)
         a(1:mb)=a(mb:1:-1)
         b(1:mb)=b(mb:1:-1)
         qa(1:mb)=qa(mb:1:-1)
         qb(1:mb)=qb(mb:1:-1)
         rho(1:mb)=rho(mb:1:-1)
         mu(1:mb)=mu(mb:1:-1)
         xi(1:mb)=xi(mb:1:-1)
      endif
      hs = 0.
      do i = rcv, src-1
         hs = hs + d(i)
      enddo
      if (hs.lt.hsmin) hs = hsmin
      if (src.eq.rcv) hs = hstot
      vs = b(src)
      call source(stype, xi(src), mu(src), si, flip)
      xmax = hstot
      do ix=1,nx
        call subtrav(mb,a,d,src,rcv,x(ix),tt0)
        t0(ix) = tt0-tb*dt
        if (xmax .LT. x(ix)) xmax=x(ix)
      enddo
      if (xmaxin .GT. xmax) xmax = xmaxin

c --- frequency and wavenumber set-up, as in subfk
      nfft2 = nfft/2
      dw = pi2/(nfft*dt)
      sigma = sigma*dw/pi2
      wc = int(nfft2*(1.-taper))
      if (wc .LT. 1) wc=1
      taper = pi/(nfft2-wc+1)
      jtop = nfft2
      jc = nfft2
      je = nfft2
      if (fcutin .GT. 0.) then
         jc = int(fcutin*nfft*dt) + 1
         je = int(1.4*fcutin*nfft*dt) + 1
         if (je .LE. jc) je = jc + 1
         jtop = min(nfft2, je)
      endif
      vs=b(src)
      pmin = pmin/vs
      pmax = pmax/vs
      kc = kc/hs
      dk = dk*pi/xmax
      const = dk/pi2
      kc = kc*kc
      nmax = 0
      do j=1,jtop
         omega = (j-1)*dw
         k=dk/2
         n = int((sqrt(kc+(pmax*omega)**2)-k)/dk)
         if (n .GT. nmax) nmax = n
      enddo
      par(1) = dw
      par(2) = sigma
      par(3) = const
      par(4) = wc
      par(5) = taper
      par(6) = jc
      par(7) = je
      par(8) = flip
      par(9) = jtop
      par(10) = dk
      par(11) = dt
      info = nmax
      if (nkmax .EQ. 0) return
      if (nkmax .LT. nmax .OR. jmax .LT. jtop) then
         info = -1
         return
      endif

c --- Bessel table, as in subfk
      k=dk/2
      do i=1,nmax
         do ix=1,nx
            z = k*x(ix)
            call besselFn(z,aj0,aj1,aj2)
            tz(ix,i) = z
            tj0(ix,i) = aj0
            tj1(ix,i) = aj1
            tj2(ix,i) = aj2
         enddo
         k = k+dk
      enddo

c --- kernel per (frequency, wavenumber); with dosum the sums of subfk
!$OMP PARALLEL DO DEFAULT(SHARED)
!$OMP& PRIVATE(j,omega,w,att,i,k,n,ix,z,aj0,aj1,aj2,uk,nf,l,filter,phi,ka_local,kb_local)
!$OMP& SCHEDULE(DYNAMIC)
      do j=1,jtop
         omega = (j-1)*dw
         w = cmplx(omega,-sigma)
         do i = 1, mb
            att = clog(w/pi2)/pi + cmplx(0.,0.5)
            ka_local(i) = w/(a(i)*(1.+att/qa(i)))
            kb_local(i) = w/(b(i)*(1.+att/qb(i)))
            ka_local(i) = ka_local(i)*ka_local(i)
            kb_local(i) = kb_local(i)*kb_local(i)
         enddo
         k=dk/2
         n = int((sqrt(kc+(pmax*omega)**2)-k)/dk)
         nk(j) = n
         if (dosum .EQ. 1) then
            do ix=1,nx
               do l=1,nCom
                  spec(ix,l,j) = 0.
               enddo
            enddo
         endif
         do i=1,n
            call kernel(k,uk,mb,stype,src,rcv,updn,ka_local,kb_local,
     &                  d,rho,mu,xi,si)
            u(:,:,i,j) = uk
            if (dosum .EQ. 1) then
               do ix=1,nx
                  z = tz(ix,i)
                  aj0 = tj0(ix,i)
                  aj1 = tj1(ix,i)
                  aj2 = tj2(ix,i)
                  spec(ix,1,j) = spec(ix,1,j) + uk(1,1)*aj0*flip
                  spec(ix,2,j) = spec(ix,2,j) - uk(1,2)*aj1
                  spec(ix,3,j) = spec(ix,3,j) - uk(1,3)*aj1
                  if (abs(z).lt.1.0e-6) then
                     nf = 0.5*(uk(2,2)+uk(2,3))
                  else
                     nf =    (uk(2,2)+uk(2,3))*aj1/z
                  endif
                  spec(ix,4,j) = spec(ix,4,j) + uk(2,1)*aj1*flip
                  spec(ix,5,j) = spec(ix,5,j) + uk(2,2)*aj0 - nf
                  spec(ix,6,j) = spec(ix,6,j) + uk(2,3)*aj0 - nf
                  if (abs(z).lt.1.0e-6) then
                     nf = (0.,0.)
                  else
                     nf = 2.*(uk(3,2)+uk(3,3))*aj2/z
                  endif
                  spec(ix,7,j) = spec(ix,7,j) + uk(3,1)*aj2*flip
                  spec(ix,8,j) = spec(ix,8,j) + uk(3,2)*aj1 - nf
                  spec(ix,9,j) = spec(ix,9,j) + uk(3,3)*aj1 - nf
               enddo
            endif
            k = k+dk
         enddo
         if (dosum .EQ. 1) then
            filter = const
            if (j.gt.wc) filter = 0.5*(1.+cos((j-wc)*taper))*filter
            if (j.gt.jc) filter = 0.5*(1.+cos(pi*(j-jc)/(je-jc)))*filter
            do ix=1,nx
               phi = omega*t0(ix)
               att = filter*cmplx(cos(phi),sin(phi))
               do l=1,nCom
                  spec(ix,l,j) = spec(ix,l,j)*att
               enddo
            enddo
         endif
      enddo
!$OMP END PARALLEL DO
      return
      end
