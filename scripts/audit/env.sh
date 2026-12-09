# Local-prefix autotools extracted with `apt-get download` + `dpkg-deb -x`
# into external/_autotools (NO sudo; nothing installed system-wide). Needed
# because isal-sys requires `./autogen.sh` (autoreconf) and this box has no
# system autotools.
_bm="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.."
export PATH="$_bm/external/_autotools/usr/bin:$PATH"
export PERL5LIB="$_bm/external/_autotools/usr/share/autoconf:$_bm/external/_autotools/usr/share/automake-1.16"
export M4="$_bm/external/_autotools/usr/bin/m4"
export AUTOM4TE="$_bm/external/_autotools/usr/bin/autom4te"
export AUTOCONF="$_bm/external/_autotools/usr/bin/autoconf"
export AUTOHEADER="$_bm/external/_autotools/usr/bin/autoheader"
export AUTOMAKE="$_bm/external/_autotools/usr/bin/automake"
export ACLOCAL="$_bm/external/_autotools/usr/bin/aclocal"
export AUTOMAKE_LIBDIR="$_bm/external/_autotools/usr/share/automake-1.16"
export ACLOCAL_PATH="$_bm/external/_autotools/usr/share/aclocal"
