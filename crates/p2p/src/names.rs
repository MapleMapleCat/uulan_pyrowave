//! Name lookups for iroh. A proxy in "fake IP" mode answers with addresses that only mean something
//! to itself, but iroh's packets go past it: such an answer is looked up again where the proxy can't
//! change it.

use iroh::dns::{BoxIter, DnsError, DnsResolver, NameserverConfig, Resolver, TxtRecordData};
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::pin::Pin;
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(4);
/// The system has so long before the others are asked too.
const PATIENCE: Duration = Duration::from_millis(300);
/// It says that there is nothing: the others have so long to say something else.
const DOUBT: Duration = Duration::from_secs(1);

type Answer<T> = Pin<Box<dyn Future<Output = Result<BoxIter<T>, DnsError>> + Send>>;

#[derive(Debug, Clone)]
struct Names {
    usual: DnsResolver,
    encrypted: DnsResolver,
}

pub fn resolver() -> DnsResolver {
    let servers = [(Ipv4Addr::new(223, 5, 5, 5), "dns.alidns.com"), (Ipv4Addr::new(1, 1, 1, 1), "cloudflare-dns.com")];
    let servers = servers.map(|(ip, name)| NameserverConfig::https(ip.into()).with_tls_server_name(name));
    DnsResolver::custom(Names { usual: DnsResolver::new(), encrypted: DnsResolver::builder().add_nameserver_configs(servers).build() })
}

/// 198.18.0.0/15, which proxies give out.
pub fn fake(ip: &Ipv4Addr) -> bool {
    ip.octets()[0] == 198 && ip.octets()[1] & 0xFE == 18
}

async fn v4(names: &DnsResolver, host: &str) -> Result<Vec<Ipv4Addr>, DnsError> {
    let all = names.lookup_ipv4(host, WAIT).await?;
    Ok(all.filter_map(|a| if let IpAddr::V4(a) = a { Some(a) } else { None }).collect())
}

/// Some routers and proxies answer nothing but addresses, or that there is no such name. So only a record
/// is believed at once; without one, `encrypted` is asked, which nobody on the way can change.
async fn told<T, E>(usual: impl Future<Output = Result<Vec<T>, E>>, encrypted: impl Future<Output = Result<Vec<T>, E>>) -> Result<Vec<T>, E> {
    let some = |r: &Result<Vec<T>, E>| r.as_ref().is_ok_and(|all| !all.is_empty());
    let nothing = |r: &Result<Vec<T>, E>| r.as_ref().is_ok_and(Vec::is_empty);
    tokio::pin!(usual, encrypted);
    let (mut a, mut b) = (tokio::time::timeout(PATIENCE, &mut usual).await.ok(), None);
    loop {
        match (a, b) {
            (Some(r), _) | (_, Some(r)) if some(&r) => return r,
            (Some(a), Some(b)) => return if nothing(&b) { b } else { a },
            (was_a, was_b) => (a, b) = (was_a, was_b),
        }
        tokio::select! {
            r = &mut usual, if a.is_none() => a = Some(r),
            r = &mut encrypted, if b.is_none() => b = Some(r),
            () = tokio::time::sleep(DOUBT), if a.as_ref().is_some_and(nothing) => b = Some(Ok(Vec::new())),
        }
    }
}

impl Resolver for Names {
    fn lookup_ipv4(&self, host: String) -> Answer<Ipv4Addr> {
        let me = self.clone();
        Box::pin(async move {
            let found = match v4(&me.usual, &host).await {
                Ok(a) if !a.iter().any(fake) => a,
                _ => v4(&me.encrypted, &host).await?,
            };
            Ok(Box::new(found.into_iter()) as BoxIter<_>)
        })
    }

    fn lookup_ipv6(&self, host: String) -> Answer<Ipv6Addr> {
        let me = self.clone();
        Box::pin(async move {
            let all = me.usual.lookup_ipv6(host, WAIT).await?;
            let all: Vec<_> = all.filter_map(|a| if let IpAddr::V6(a) = a { Some(a) } else { None }).collect();
            Ok(Box::new(all.into_iter()) as BoxIter<_>)
        })
    }

    fn lookup_txt(&self, host: String) -> Answer<TxtRecordData> {
        let me = self.clone();
        Box::pin(async move {
            let ask = async |names: &DnsResolver, wait| match names.lookup_txt(host.clone(), wait).await {
                Ok(all) => Ok(all.collect::<Vec<_>>()),
                Err(DnsError::NxDomain { .. }) => Ok(Vec::new()),
                Err(e) => Err(e),
            };
            let all = told(ask(&me.usual, WAIT / 2), ask(&me.encrypted, WAIT)).await?;
            Ok(Box::new(all.into_iter()) as BoxIter<_>)
        })
    }

    fn clear_cache(&self) {
        self.usual.clear_cache();
        self.encrypted.clear_cache();
    }

    fn reset(&self) -> Box<dyn Resolver> {
        let me = self.clone();
        me.usual.reset();
        me.encrypted.reset();
        Box::new(me)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_is_found_whoever_has_it() {
        type Said = Result<Vec<&'static str>, ()>;
        let of = |a: (u64, Said), b: (u64, Said)| {
            let after = async |(ms, said): (u64, Said)| {
                tokio::time::sleep(Duration::from_millis(ms)).await;
                said
            };
            let t0 = std::time::Instant::now();
            let said = crate::runtime().block_on(told(after(a), after(b)));
            (said, t0.elapsed().as_millis())
        };
        let ours = || Ok(vec!["uulan=192.0.2.1"]);
        // The system knows it: nobody else is waited for.
        let (said, ms) = of((0, ours()), (5000, Err(())));
        assert!(said == ours() && ms < 300, "{ms} ms");
        // It says that there is nothing, fails, or takes its time.
        for usual in [(0, Ok(vec![])), (0, Err(())), (2000, Err(()))] {
            let (said, ms) = of(usual, (20, ours()));
            assert!(said == ours() && ms < 1000, "{ms} ms");
        }
        // There is nothing, as far as anybody knows.
        assert_eq!(of((0, Ok(vec![])), (20, Ok(vec![]))).0, Ok(vec![]));
        assert_eq!(of((0, Err(())), (20, Ok(vec![]))).0, Ok(vec![]));
        assert_eq!(of((0, Err(())), (20, Err(()))).0, Err(()));
        let (said, ms) = of((0, Ok(vec![])), (5000, ours()));
        assert!(said == Ok(vec![]) && ms < 2000, "{ms} ms");
    }
}
