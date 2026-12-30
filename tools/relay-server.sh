#!/bin/bash
# Sets up a server of one's own for 外网直连 (iroh-relay), where computers find each other, on a machine
# with a public IP, and says what to put into the DNS. Run it again to change or update it.
#
#   tools/relay-server.sh root@1.2.3.4                      by its IP: no domain, so no ICP filing (备案)
#   tools/relay-server.sh root@1.2.3.4 relay.example.com    by a domain that leads there
#
# Options: --port N (443 with a domain, 8443 without), --ip A (the public one, if ssh goes by a name),
# --webroot DIR (a web server has port 80: the directory of its default site, e.g. /var/www/html, for the
# certificate), --remove. The machine: Debian, Ubuntu or the like with systemd, its firewall open for
# TCP 80 (for the certificate, now and every few days), the port, and UDP 7842. The certificate is Let's
# Encrypt's, whose terms (https://letsencrypt.org/repository/) you accept by running this.
set -euo pipefail

relay=1.7.0 lego=5.10.3
usage() { sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 1; }
fail() { echo "$*" >&2; exit 1; }

to='' domain='' ip='' port='' webroot='' remove=''
while [ $# -gt 0 ]; do
  case $1 in
    --port) port=${2:-}; shift ;;
    --ip) ip=${2:-}; shift ;;
    --webroot) webroot=${2:-}; shift ;;
    --remove) remove=1 ;;
    -*) usage ;;
    *) if [ -z "$to" ]; then to=$1; elif [ -z "$domain" ]; then domain=$1; else usage; fi ;;
  esac
  shift
done
[ -n "$to" ] || usage
case $domain in *[!A-Za-z0-9.-]*) fail "域名不对：$domain" ;; esac
case $webroot in ''|/*) ;; *) fail "--webroot 要写完整路径：$webroot" ;; esac
case $webroot in *[!A-Za-z0-9._/-]*) fail "--webroot 的路径不对：$webroot" ;; esac

work=$(mktemp -d)
# (One connection for everything: a password is asked for once.)
on() { ssh -o ControlMaster=auto -o ControlPath="$work/ssh" -o ControlPersist=60 "$to" "$@"; }
trap 'ssh -o ControlPath="$work/ssh" -O exit "$to" 2>/dev/null || true; rm -rf "$work"' EXIT
root='$([ "$(id -u)" = 0 ] || echo sudo -n)'

if [ -n "$remove" ]; then
  on "$root bash -s" <<'END'
systemctl disable --now uulan-relay.service uulan-relay-cert.timer 2>/dev/null
asked=$(cat /etc/uulan-relay/webroot 2>/dev/null)
[ -z "$asked" ] || rmdir "$asked/.well-known/acme-challenge" "$asked/.well-known" 2>/dev/null
rm -rf /etc/systemd/system/uulan-relay*.{service,timer} /usr/local/lib/uulan-relay /etc/uulan-relay /var/lib/uulan-relay
systemctl daemon-reload
END
  echo "已从 $to 删除"
  exit
fi

four='^[0-9]{1,3}(\.[0-9]{1,3}){3}$'
if [ -z "$domain" ] && [ -z "$ip" ]; then
  ip=$(ssh -G "$to" | awk '$1 == "hostname" { print $2 }')
fi
[ -n "$domain" ] || [[ $ip =~ $four ]] || fail "不知道服务器的公网 IPv4，请加上 --ip 1.2.3.4"
name=${domain:-$ip}
port=${port:-$([ -n "$domain" ] && echo 443 || echo 8443)}
[[ $port =~ ^[0-9]+$ ]] && [ "$port" -ne 80 ] || fail "端口不对：$port（80 要留给证书）"
at=$name$([ "$port" = 443 ] || echo ":$port")

# The programs, fetched here: from servers in China GitHub is often out of reach.
machine=$(on uname -m)
case $machine in
  x86_64) sums=(5bae9cb4a5cc08a727d2dc8cb1572908daf1311db60daff863b60cb021f53704 7cc659e72831edb002a772269b8c23eddb258f620ab2b3406bda52ea3223aa24) arch=amd64 ;;
  aarch64) sums=(20ce9b66f2f288e6c7ae7debd3db798c9ae0d3a6d2ed3d16d7ef825377062171 0332bfe7917da3799c1d0e0cba9e4720bdcb757cd7bd2d25495580079be42999) arch=arm64 ;;
  *) fail "不支持这种处理器：$machine" ;;
esac
kept=${XDG_CACHE_HOME:-$HOME/.cache}/uulan
mkdir -p "$kept" "$work/files"
fetch() {
  local file=$kept/${1##*/}
  if ! echo "$2  $file" | shasum -a 256 -c - >/dev/null 2>&1; then
    echo "下载 ${1##*/}"
    curl -fL --progress-bar -o "$file" "$1"
    echo "$2  $file" | shasum -a 256 -c - >/dev/null || fail "下载的文件校验不对：$file"
  fi
  mkdir "$work/$3"
  tar xzf "$file" -C "$work/$3"
  find "$work/$3" -type f -name "$3" -exec cp {} "$work/files/" \;
  [ -f "$work/files/$3" ] || fail "$file 里没有 $3"
}
fetch "https://github.com/n0-computer/iroh/releases/download/v$relay/iroh-relay-v$relay-$machine-unknown-linux-musl.tar.gz" "${sums[0]}" iroh-relay
fetch "https://github.com/go-acme/lego/releases/download/v$lego/lego_v${lego}_linux_$arch.tar.gz" "${sums[1]}" lego

cat > "$work/files/relay.toml" <<END
# (Port 80 is for the certificate.)
http_bind_addr = "127.0.0.1:3340"
enable_quic_addr_discovery = true
enable_metrics = false

[tls]
https_bind_addr = "ANY:$port"
cert_mode = "Reloading"
manual_cert_path = "/var/lib/uulan-relay/certificates/relay.crt"
manual_key_path = "/var/lib/uulan-relay/certificates/relay.key"

# Enough for finding each other, too little to carry anything else for strangers.
[limits.client.rx]
bytes_per_second = 4096
max_burst_bytes = 16384
END

common="User=uulan-relay
StateDirectory=uulan-relay
StateDirectoryMode=0700
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes"
cat > "$work/files/uulan-relay.service" <<END
[Unit]
Description=iroh-relay for uulan
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=/usr/local/lib/uulan-relay/iroh-relay --config-path /etc/uulan-relay/relay.toml
Restart=always
RestartSec=5
LimitNOFILE=65536
$common

[Install]
WantedBy=multi-user.target
END
# (The relay reads the certificate again every day. One for an IP lasts six days, and is renewed after three.)
cat > "$work/files/uulan-relay-cert.service" <<END
[Unit]
Description=Certificate of uulan-relay
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/local/lib/uulan-relay/lego run --accept-tos --account-id uulan --path /var/lib/uulan-relay --http --key-type EC256 --cert.name relay --domains $name$([ -n "$domain" ] || echo " --profile shortlived")$([ -z "$webroot" ] || echo " --http.webroot $webroot")
$common$([ -z "$webroot" ] || printf '\nReadWritePaths=%s' "$webroot/.well-known/acme-challenge")
END
cat > "$work/files/uulan-relay-cert.timer" <<END
[Unit]
Description=Renews the certificate of uulan-relay

[Timer]
OnCalendar=*-*-* 0/8:00:00
RandomizedDelaySec=2h
Persistent=true

[Install]
WantedBy=timers.target
END
cat > "$work/files/setup.sh" <<'END'
set -euo pipefail
umask 022
cd "$(dirname "$0")"
port=$1 name=$2 webroot=${3:-}
command -v systemctl >/dev/null || { echo "这台服务器没有 systemd" >&2; exit 1; }
[ -z "$webroot" ] || [ -d "$webroot" ] || { echo "服务器上没有这个目录：$webroot" >&2; exit 1; }
for p in $([ -n "$webroot" ] || echo 80) "$port"; do
  if command -v ss >/dev/null && ss -Hltnp "sport = :$p" | grep -v iroh-relay >&2; then
    echo "服务器的 TCP $p 端口已被别的程序占用（见上）" >&2
    [ "$p" != 80 ] || echo "如果是网站服务器，加上 --webroot 和它默认网站的目录，比如 --webroot /var/www/html" >&2
    exit 1
  fi
done
id uulan-relay >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin uulan-relay
[ -e /proc/net/if_inet6 ] && any='[::]' || any=0.0.0.0
sed -i "s/ANY/$any/" relay.toml
install -d /usr/local/lib/uulan-relay /etc/uulan-relay
install -m 755 iroh-relay lego /usr/local/lib/uulan-relay/
install -m 644 relay.toml /etc/uulan-relay/
rm -f /etc/uulan-relay/webroot
if [ -n "$webroot" ]; then
  install -d "$webroot/.well-known"
  install -d -o uulan-relay "$webroot/.well-known/acme-challenge"
  echo "$webroot" > /etc/uulan-relay/webroot
fi
install -m 644 uulan-relay.service uulan-relay-cert.service uulan-relay-cert.timer /etc/systemd/system/
systemctl daemon-reload
# (Another name than before: its certificate is no use.)
if [ "$(cat /etc/uulan-relay/name 2>/dev/null)" != "$name" ]; then
  rm -rf /var/lib/uulan-relay/certificates
  echo "$name" > /etc/uulan-relay/name
fi
echo "申请证书"
systemctl start uulan-relay-cert.service || {
  journalctl -u uulan-relay-cert.service -n 15 --no-pager -o cat >&2
  echo "没拿到证书。请确认安全组和防火墙放行了 TCP 80，$name 就是这台服务器的公网地址" >&2
  exit 1
}
systemctl enable --quiet uulan-relay.service uulan-relay-cert.timer
systemctl restart uulan-relay.service uulan-relay-cert.timer
END

echo "安装到 $to"
COPYFILE_DISABLE=1 tar cz --no-xattrs -C "$work/files" . | on "d=\$(mktemp -d) && tar xz -C \"\$d\" && $root bash \"\$d/setup.sh\" $port $name $webroot; r=\$?; rm -rf \"\$d\"; exit \$r"

for _ in 1 2 3 4 5; do
  sleep 1
  curl -fsS --noproxy '*' -m 5 -o /dev/null "https://$at/healthz" 2>"$work/why" && ok=1 && break
done
[ -n "${ok:-}" ] || fail "装好了，但从这里连不上 https://$at ：$(cat "$work/why")
请在云服务商的安全组和服务器的防火墙里放行 TCP $port"

cat <<END

✓ https://$at 可以用

在你的域名下加一条解析记录（主机记录可以换成别的名字）：

  主机记录  uulan
  类型      TXT
  记录值    uulan=$at

然后在被控端「外网直连」的「服务器」里填 uulan.你的域名。以后换服务器只改这条记录。
没有域名就直接填 $at。
END
