// 外网直连 from a page: finds the computer by its 设备码 at one's own servers or iroh's, tells it
// how this network is, and has as many WebRTC connections as it says try the ways it says, until one gets through.
// What to try is thought out there (crates/p2p/src/web), as between two uulans. Nothing of the
// session goes over a server.

const SERVERS = ['aps1-1', 'euc1-1', 'use1-1', 'usw1-1'].map((n) => `wss://${n}.relay.n0.iroh.link`);
/** Where uulan's own are told, which are asked before those; '': there are none. It is no server itself
 * (crates/p2p/src/servers.rs). */
const OURS = 'uulan.grok.eat';
/** They look names up for pages. */
const NAMES = ['https://dns.alidns.com/resolve', 'https://cloudflare-dns.com/dns-query'];
/** They tell what address one is seen as (crates/p2p/src/stun.rs). */
const STUN = ['stun.miwifi.com:3478', 'stun.chat.bilibili.com:3478', 'stun.hitv.com:3478', 'stun.douyucdn.cn:18000'];
const STUN_6 = ['stun.hitv.com:3478', 'stun.cloudflare.com:3478'];
/** The same where no UDP gets out: websites. */
const SITES = ['https://myip.ipip.net/json', 'https://www.cloudflare.com/cdn-cgi/trace'];
/** Connections that ask them, two each: whether both see the same. */
const ASK = 4;
/** Those of a network that keeps its ports, for a computer whose doesn't: it may well ask for them. */
const ASK_MORE = 16;
const APART_MS = 10;
const LOOK_MS = 1500, SILENT_MS = 600;
/** The second server's answer should be here so long after the first one's. */
const SECOND_MS = 120;
/** What was seen before is still true of the network. */
const KNOWN_MS = 600_000;
/** So long before a round ends, the next one's connections ask. */
const EARLY_MS = 500;
/** Connections for one look: Chrome allows a page 500, those that are closed included. */
const MOST = 480;
const AGAIN_MS = 1000, ANSWER_MS = 20_000;
/** All servers know the question: it is answered by then, or nobody is there. */
const ALL_TOLD_MS = 8000;
/** One's own servers have so long before iroh's are called (HEAD_START in crates/p2p/src/lib.rs). */
const HEAD_START_MS = 1000;
/** A server that isn't there by then is called anew: what got lost would be sent again ever later. */
const CALL_MS = 4000;
/** A way nobody uses is there for the next session so long. */
const KEPT_MS = 30_000;
/** Messages on the reliable channels: small, or packets would wait for them. */
export const PART = 4096;
export const PACKETS = 0;

const utf8 = new TextEncoder(), text = new TextDecoder();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const join = (...all) => {
  const b = new Uint8Array(all.reduce((n, a) => n + a.length, 0));
  let at = 0;
  for (const a of all) {
    b.set(a, at);
    at += a.length;
  }
  return b;
};
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

export const NOBODY = '找不到这台电脑。请检查设备码，并确认对方电脑开着、uulan 是新版、在「本机」页打开了「外网」';
export const NO_SERVER = '连不上用来找电脑的服务器，请检查这台设备的网络';
export const NOT_STRAIGHT = '找到了对方，但两边的网络不允许直连。换个网络（比如手机热点）再试';
export const NO_WEBRTC = '这个浏览器不支持直连（WebRTC），或它被插件关掉了。换一个浏览器再试';

/** A 设备码 as typed, or the page's link with one (crates/core/src/code.rs): {digits, server}; null: it isn't one. */
export function parseCode(typed) {
  const m = /^([\d\s-]+)(?:@(?:https:\/\/)?([\w.-]+(?::\d{1,5})?)\/?)?\s*$/.exec(typed.trim().replace(/^https:\/\/[^#]*#/, ''));
  const digits = m?.[1].replace(/\D/g, '') ?? '';
  if (digits.length !== 12 || digits[0] === '0') return null;
  const sum = [...digits].reverse().reduce((n, d, i) => n + (i % 2 ? Math.floor((d * 2) / 10) + ((d * 2) % 10) : +d), 0);
  return sum % 10 ? null : { digits, server: m[2] ?? '' };
}
export const spaced = (digits) => digits.replace(/\D/g, '').replace(/(\d{3})(?=\d)/g, '$1 ');

/** What happens while a way is looked for, for the logs: in the end the computer's has it as well. */
class Notes {
  constructor() {
    this.began = performance.now();
    this.all = [];
  }

  add(what) {
    const s = ((performance.now() - this.began) / 1000).toFixed(2);
    if (this.all.length < 60) this.all.push(`${s.padStart(6)} ${what.slice(0, 600)}`);
  }

  toString() {
    return this.all.join('\n');
  }
}
/** How many there are of each: "3 failed, 1 new". */
const counted = (all) => [...new Set(all)].map((v) => `${all.filter((w) => w === v).length} ${v}`).join(', ') || 'none';
const listed = (all) => (all.length ? all.slice(0, 16).join(' ') + (all.length > 16 ? ` and ${all.length - 16} more` : '') : 'none');

// ---- meeting ----

/** The servers that `name` (with its port) stands for: those in its TXT records, "uulan=1.2.3.4:8443",
 * or itself (crates/p2p/src/servers.rs). */
async function behind(name) {
  if (/^[\d.]+(:\d+)?$/.test(name)) return [name];
  const ask = async (url) => {
    const how = { headers: { accept: 'application/dns-json' }, credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(4000) };
    const { Status, Answer } = await (await fetch(`${url}?name=${name.replace(/:\d+$/, '')}&type=TXT`, how)).json();
    if (Status !== 0 && Status !== 3) throw new Error(`DNS: ${Status}`);
    // (A long record comes as several strings.)
    return (Answer ?? []).filter((a) => a.type === 16).map((a) => a.data.replace(/"\s+"/g, '').replace(/^"|"$/g, ''));
  };
  const told = await Promise.any((globalThis.uulanNames ?? NAMES).map(ask)).catch(() => []);
  const all = told.flatMap((r) => /^\s*uulan=(.*)$/i.exec(r)?.[1].split(/[ ,;]+/) ?? []).map((s) => s.replace(/^https:\/\//, '').replace(/\/$/, ''));
  const good = [...new Set(all)].filter((s) => /^([\w.-]+|\[[\da-f:]+\])(:\d{1,5})?$/i.test(s));
  return good.length ? good.slice(0, 4) : name === OURS ? [] : [name];
}

/** What both make of the 设备码: the computer's name at the servers, and the key for what is said there. */
async function keys({ digits }, sign) {
  const { subtle } = crypto;
  const password = await subtle.importKey('raw', utf8.encode(digits), 'PBKDF2', false, ['deriveBits']);
  const key = await subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt: utf8.encode('uulan device code'), iterations: 200_000 }, password, 256);
  const from = await subtle.importKey('raw', key, 'HKDF', false, ['deriveBits']);
  const derived = (info) => subtle.deriveBits({ name: 'HKDF', hash: 'SHA-256', salt: utf8.encode('uulan web'), info: utf8.encode(info) }, from, 256);
  const [door, words] = await Promise.all([derived('door'), derived('words')]);
  const host = (await sign(new Uint8Array(door))).slice(0, 32);
  return { host, words: await subtle.importKey('raw', words, 'AES-GCM', false, ['encrypt', 'decrypt']) };
}

/** A connection to one of the servers (iroh-relay, src/protos): `heard(from, bytes)`. */
class Line {
  constructor(server, me, sign, heard, notes) {
    Object.assign(this, { server, me, sign, heard, notes, up: false, calls: 0 });
    this.ready = new Promise((ready) => (this.met = ready));
    this.call();
  }

  /** Until it is there; and again when it is cut. */
  call() {
    const ws = (this.ws = new WebSocket(`${this.server}/relay`, ['iroh-relay-v2', 'iroh-relay-v1']));
    ws.binaryType = 'arraybuffer';
    const again = () => {
      if (this.closed || this.ws !== ws) return;
      this.up = false;
      ws.close();
      this.notes.add(`${this.server} isn't there, called again`);
      this.call();
    };
    this.late = setTimeout(again, CALL_MS * 1.5 ** this.calls++);
    ws.onclose = () => {
      if (this.closed || this.ws !== ws) return;
      this.up = false;
      clearTimeout(this.late);
      this.late = setTimeout(again, 500);
    };
    ws.onmessage = async ({ data }) => {
      const b = new Uint8Array(data), body = b.subarray(1);
      switch (b[0]) {
        case 0: {
          const name = await this.sign(join(this.me, body.subarray(0, 16)));
          return ws.readyState === 1 && ws.send(join([1], name.subarray(0, 32), [64], name.subarray(32, 96)));
        }
        case 2:
          clearTimeout(this.late);
          this.up = true;
          this.notes.add(`${this.server} is there`);
          return this.met();
        case 6:
          return this.heard(body.subarray(0, 32), body.subarray(33), this);
        case 9:
          return this.send(join([10], body));
      }
    };
  }

  send(b) {
    if (this.ws.readyState === 1) this.ws.send(b);
  }

  close() {
    this.closed = true;
    clearTimeout(this.late);
    this.ws.close();
  }
}

/** The talk with one computer, at whatever server it answers. */
class Talk {
  constructor(code, sign, notes) {
    this.sign = sign;
    this.notes = notes;
    this.number = 0;
    this.me = crypto.getRandomValues(new Uint8Array(32));
    this.lines = [];
    this.keys = keys(code, sign);
    this.waiting = null;
    const own = code.server || OURS;
    const told = own ? behind(own) : Promise.resolve([]);
    this.open = Promise.all([this.keys, sign(this.me)]).then(([, name]) => {
      this.name = name.slice(0, 32);
      this.meet(told);
    });
  }

  /** Calls one's own servers; and iroh's, if there are none, or once those don't lead to the computer. */
  async meet(told) {
    let some = null;
    const own = told.then((all) => {
      this.call(all.map((s) => `wss://${s}`));
      some = all.length > 0;
    });
    // (As long as nothing is asked, it's enough that one is there.)
    const good = () => this.line?.up || (!this.frame && this.lines.some((l) => l.up));
    for (let since = performance.now(); some !== false && performance.now() - since < HEAD_START_MS; await sleep(50)) {
      if (this.closed) return;
      if (good()) since = performance.now();
    }
    if (some) this.notes.add("not found there soon enough: iroh's servers too");
    // (Servers on this computer: tests.)
    this.call(globalThis.uulanServers ?? SERVERS);
    await own;
    this.all = true;
  }

  call(servers) {
    if (this.closed) return;
    for (const s of servers) {
      const line = new Line(s, this.me, this.sign, (from, b, line) => this.heard(from, b, line), this.notes);
      this.lines.push(line);
      // What is being asked, it is asked too.
      line.ready.then(() => this.frame && !this.line && !this.told.has(line) && this.tell(line));
    }
  }

  tell(line) {
    if (!line.up) return;
    this.told.add(line);
    line.send(this.frame);
  }

  /** Bound to the way it goes and to this page. */
  bound(way) {
    return join([way], this.name);
  }

  async heard(from, b, line) {
    const { host, words } = await this.keys;
    if (!same(from, host) || b.length < 28) return;
    let v;
    try {
      const alg = { name: 'AES-GCM', iv: b.slice(0, 12), additionalData: this.bound(1) };
      v = JSON.parse(text.decode(await crypto.subtle.decrypt(alg, words, b.slice(12))));
    } catch {
      return;
    }
    if (v.number !== this.waiting?.number) return;
    if (this.line !== line) this.notes.add(`the computer is at ${line.server}`);
    this.line = line;
    this.waiting.done(v);
  }

  async sealed(v) {
    const { host, words } = await this.keys;
    const iv = crypto.getRandomValues(new Uint8Array(12)), plain = utf8.encode(JSON.stringify(v));
    const sealed = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv, additionalData: this.bound(0) }, words, plain));
    return join([4], host, [0], iv, sealed);
  }

  /** The computer's answer; throws what to tell the user. */
  async ask(v) {
    await this.open;
    const number = ++this.number;
    // To where it answered, or everywhere as soon as one is there.
    this.frame = await this.sealed({ ...v, number });
    this.told = new Set();
    const answer = new Promise((done) => (this.waiting = { number, done }));
    let until = performance.now() + ANSWER_MS, all = false;
    for (;;) {
      if (this.line && !this.line.up) this.line = null;
      for (const l of this.line ? [this.line] : this.lines) this.tell(l);
      const got = await Promise.race([answer, sleep(AGAIN_MS)]);
      if (got) {
        this.frame = null;
        // (Older ones don't.)
        this.hearsOver = !!got.over;
        return got;
      }
      if (this.closed) throw new Error('closed');
      if (!all && this.all && this.lines.every((l) => this.told.has(l))) {
        all = true;
        until = Math.min(until, performance.now() + ALL_TOLD_MS);
      }
      if (performance.now() > until) throw new Error(this.told.size ? NOBODY : NO_SERVER);
    }
  }

  /** Tells the computer that it is over, with what was noted here. */
  async over(notes) {
    if (this.hearsOver && this.line?.up) this.line.send(await this.sealed({ number: ++this.number, round: 0, over: `${navigator.userAgent}\n${notes}` }));
  }

  close() {
    this.closed = true;
    for (const l of this.lines) l.close();
  }
}

// ---- trying ----

/** One of the connections that try. */
class Probe {
  constructor(stun, certificates, through) {
    this.seen = [];
    this.asks = stun.length;
    this.kind = stun === STUN_6 ? 'IPv6 or home' : 'own';
    // (Some servers answer over both: two addresses of one connection would look like changing ports.)
    const six = stun === STUN_6;
    this.began = performance.now();
    this.pc = new RTCPeerConnection({ certificates, bundlePolicy: 'max-bundle', iceServers: stun.length ? [{ urls: stun.map((s) => `stun:${s}`) }] : [] });
    // (Its numbers are said on both sides, not agreed on. This one only makes there be something.)
    this.channel = this.pc.createDataChannel('', { negotiated: true, id: 1000 });
    this.channel.onopen = () => through(this);
    this.pc.onicecandidate = ({ candidate: c }) => {
      if (c === null) this.complete = true;
      if (!c?.candidate) return;
      const [, , proto, , address, port, , type] = c.candidate.split(' ');
      if (type !== 'srflx' || proto.toLowerCase() !== 'udp' || address.includes(':') !== six) return;
      const at = address.includes(':') ? `[${address}]:${port}` : `${address}:${port}`;
      this.first ??= performance.now();
      if (!this.seen.includes(at)) this.seen.push(at);
    };
    // (It may be closed before it is done.)
    this.offered = this.pc.setLocalDescription().catch(() => {});
  }

  /** Whether it has seen all there is to see. (The browser says so itself only once every name that
   * can't be looked up has timed out; and nothing when two servers see the same.) */
  get looked() {
    if (this.complete || this.seen.length >= Math.max(this.asks, 2)) return true;
    return !!this.first && performance.now() - this.first > Math.max(SECOND_MS, (this.first - this.began) * 0.6);
  }

  /** Tries those places, where the computer is `host` (`Hears` in crates/p2p/src/web/mod.rs). */
  async go(host, places, tcp) {
    if (!places.length) return;
    await this.offered;
    if (this.pc.signalingState !== 'have-local-offer') return;
    const mid = /^a=mid:(.*)$/m.exec(this.pc.localDescription.sdp)?.[1].trim() ?? '0';
    const candidates = places.map((at, i) => {
      const [, address, port] = /^\[?(.*?)\]?:(\d+)$/.exec(at);
      return `a=candidate:${i + 1} 1 ${tcp ? 'tcp' : 'udp'} ${2130706431 - i} ${address} ${port} typ host${tcp ? ' tcptype passive' : ''}`;
    });
    const sdp = [
      'v=0', 'o=- 1 1 IN IP4 127.0.0.1', 's=-', 't=0 0', 'a=ice-lite', `a=group:BUNDLE ${mid}`,
      'm=application 9 UDP/DTLS/SCTP webrtc-datachannel', 'c=IN IP4 0.0.0.0', `a=mid:${mid}`,
      `a=ice-ufrag:${host.name}`, `a=ice-pwd:${host.password}`, `a=fingerprint:sha-256 ${host.fingerprint}`,
      'a=setup:passive', 'a=sctp-port:5000', 'a=max-message-size:65536', ...candidates, 'a=end-of-candidates', '',
    ].join('\r\n');
    await this.pc.setRemoteDescription({ type: 'answer', sdp });
  }

  close() {
    this.channel.onopen = null;
    this.pc.onicecandidate = null;
    this.pc.close();
  }
}

let before = []; // [when, address]: what this network was seen as

/** This network's addresses, as websites see them. */
async function addresses() {
  const one = async (url) => (await fetch(url, { cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(2500) })).text();
  const all = await Promise.allSettled((globalThis.uulanSites ?? SITES).map(one));
  const ip = (t) => /(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])/.exec(t)?.[0];
  return [...new Set(all.map((r) => ip(r.value ?? '')).filter(Boolean))];
}
/** Where this system takes the ports for its connections from. */
const PORTS = /Android|Linux|CrOS/.test(navigator.userAgent) ? [32768, 60999] : [49152, 65535];

const portOf = (at) => at.slice(at.lastIndexOf(':') + 1), ipOf = (at) => at.slice(0, at.lastIndexOf(':'));

/** How this network is. `own`: connections that have one port for everybody; if it has several addresses,
 * `lines` is where each of them may be. Otherwise `seen`: what they all were seen as. */
async function look(probes, silent) {
  const began = performance.now(), passed = () => performance.now() - began;
  const enough = () => probes.filter((p) => p.looked).length >= probes.length * 0.75;
  while (!enough() && passed() < (probes.some((p) => p.seen.length) ? LOOK_MS : silent ? SILENT_MS : LOOK_MS)) await sleep(20);
  const some = probes.filter((p) => p.seen.length);
  // (Those that are counted are given out in this order; the others in none.)
  const now = some.flatMap((p) => p.seen).sort((a, b) => portOf(a) - portOf(b)), ips = [...new Set(now.map(ipOf))];
  if (some.every((p) => new Set(p.seen.map(portOf)).size === 1)) {
    if (some.every((p) => p.seen.length === 1)) return { own: some, lines: [], seen: [], now: 0, several: ips.length > 1 };
    const lines = some.map((p) => ips.slice(0, 8).map((ip) => `${ip}:${portOf(p.seen[0])}`));
    return { own: some, lines, seen: now, now: now.length, several: true };
  }
  const t = performance.now();
  before = before.filter(([at]) => t - at < KNOWN_MS);
  const seen = [...before.map(([, a]) => a), ...now].slice(-128);
  before.push(...now.map((a) => [t, a]));
  return { own: [], lines: [], seen, now: now.length, several: ips.length > 1 };
}

/** Rounds of tries, each as the computer says; null: none got through. */
async function rounds(talk, probe, state, notes) {
  let last = [], ip = [], servers = [], sites = null;
  /** The connections of a round, and how the network is. */
  const prepare = async () => {
    const mine = [], asking = [];
    const add = (stun) => {
      const p = state.over ? null : probe(stun);
      if (p) mine.push(p);
      return p;
    };
    const six = add(STUN_6);
    const grow = async (n) => {
      for (let i = 0; i < n; i++) {
        // (Of the servers the computer knows, more: that shows more of this network's addresses.)
        const k = asking.length, [of, n] = servers.length ? [servers, Math.min(5, servers.length)] : [STUN, 2];
        const p = add(Array.from({ length: n }, (_, i) => of[(k * (n - 1) + i) % of.length]));
        if (!p) return;
        asking.push(p);
        await sleep(APART_MS);
      }
    };
    const ask = () => (sites ??= addresses().then((all) => (ip = all)));
    sleep(SILENT_MS).then(() => asking.some((p) => p.seen.length) || ask());
    await grow(ASK);
    const net = await look(asking, ip.length > 0);
    if (net.several || !net.own.length || last.length) ask();
    if (!net.own.length && !net.seen.length) await sites;
    // (Which of its addresses connections over TCP have, if those are to be tried at once.)
    else if (net.several) await Promise.race([sites, sleep(400)]);
    return { mine, asking, add, grow, six, net };
  };
  let next = prepare();
  for (let round = 0; !state.over; round++) {
    const r = await next, { mine, asking, add, grow, six } = r;
    let { net } = r, grown = null;
    const about = () => {
      const own = net.lines.length ? [] : net.own.map((p) => p.seen[0]);
      const how = own.length ? `one port each: ${listed(own)}` : net.lines.length ? `one port each, on several addresses: ${listed(net.seen)}` : net.seen.length ? `ports change: ${listed(net.seen.slice(-net.now))}` : `no UDP; seen by websites as ${listed(ip)}`;
      notes.add(`round ${round}: ${asking.length} asked STUN; ${how}; IPv6: ${six ? listed(six.seen) : 'none'}`);
      return { round, own, lines: net.lines, seen: net.seen, now: net.now, ip, ports: PORTS, six: six?.seen.filter((a) => a[0] === '[') ?? [] };
    };
    if (net.own.length) grown = grow(ASK_MORE - ASK);
    let to = await talk.ask(about());
    while (to.more && !state.over) {
      await grown;
      await grow(Math.min(ASK_MORE, net.own.length + to.more) - asking.length);
      net = await look(asking);
      to = await talk.ask(about());
    }
    if (state.over) return null;
    servers = to.stun ?? [];
    // (One that is about to get through may do so until now.)
    last.forEach((p) => p !== state.won && p.close());
    last = mine;
    const go = [six?.go(to, [...to.six, ...to.here]), ...net.own.map((p, i) => p.go(to, to.own[i] ?? []))];
    const some = async ([n, places], tcp) => {
      for (let i = 0; i < n; i++) {
        const p = add([]);
        if (!p) return;
        p.kind = tcp ? 'new over TCP' : 'new over UDP';
        go.push(p.go(to, places, tcp));
        if (i % 8 === 7) await sleep(4);
      }
    };
    await some(to.new, false);
    await some(to.also ?? [0, []], true);
    const failed = (await Promise.allSettled(go)).filter((g) => g.status === 'rejected').map((g) => String(g.reason));
    notes.add(`round ${round}: tries ${to.own.length} own, ${to.new[0]} new over UDP, ${to.also?.[0] ?? 0} over TCP, for ${to.within} ms${failed.length ? `; not started: ${counted(failed)}` : ''}`);
    await sleep(to.within - EARLY_MS);
    if (!to.last) next = prepare();
    await sleep(EARLY_MS);
    if (state.over) return null;
    notes.add(`round ${round}: nothing yet: ${counted(mine.map((p) => `${p.kind} ${p.pc.iceConnectionState}`))}`);
    if (to.last) return null;
  }
  return null;
}

/** A way to the computer with that 设备码: {pc, probe}. Throws what to tell the user. */
async function find(code, sign, signal) {
  if (!globalThis.RTCPeerConnection) throw new Error(NO_WEBRTC);
  const notes = new Notes(), talk = new Talk(code, sign, notes), all = new Set(), state = { over: false, won: null };
  let end = 'stopped';
  try {
    const certificate = await RTCPeerConnection.generateCertificate({ name: 'ECDSA', namedCurve: 'P-256' });
    let got;
    const through = new Promise((r) => (got = r));
    /** null: there can be no more. */
    const probe = (stun) => {
      if (all.size >= MOST) return null;
      try {
        const p = new Probe(stun, [certificate], (p) => {
          state.won ??= p;
          got(state.won);
        });
        all.add(p);
        return p;
      } catch (e) {
        notes.add(`no more than ${all.size} connections: ${e.message}`);
        return null;
      }
    };
    const stopped = new Promise((_, no) => signal.addEventListener('abort', () => no(new Error('stopped')), { once: true }));
    const won = await Promise.race([through, rounds(talk, probe, state, notes), stopped]);
    if (!won) throw new Error(NOT_STRAIGHT);
    end = `through, by one of those: ${won.kind}`;
    return { pc: won.pc, probe: won };
  } catch (e) {
    end = signal.aborted ? 'stopped' : e.message;
    throw e;
  } finally {
    state.over = true;
    notes.add(end);
    console.log(`外网直连:\n${notes}`);
    for (const p of all) if (p !== state.won || signal.aborted) p.close();
    // (It isn't waited for.)
    talk.over(notes).catch(() => {}).finally(() => talk.close());
  }
}

/** Ways to computers, kept as long as they are good. `sign`: the core's `relay_name`. */
export class Far {
  constructor(sign) {
    this.sign = sign;
    this.way = null;
  }

  /** `lost`: once it is no way any more. */
  async open(typed, lost) {
    const code = parseCode(typed);
    if (!code) throw new Error('设备码不对，请再核对一遍');
    const key = JSON.stringify(code);
    clearTimeout(this.rest);
    if (this.way?.key === key && this.way.pc.connectionState === 'connected') return Object.assign(this.way, { lost });
    this.close();
    const stop = (this.stop = new AbortController());
    const { pc, probe } = await find(code, this.sign, stop.signal);
    const way = (this.way = { key, pc, probe, next: 1, gone: false, lost });
    let waits = 0;
    const gone = () => {
      if (way.gone) return;
      way.gone = true;
      way.lost?.();
      // (After it, or it looks as if the other end had closed the channels.)
      setTimeout(() => pc.close());
    };
    pc.onconnectionstatechange = () => {
      clearTimeout(waits);
      if (['failed', 'closed'].includes(pc.connectionState)) gone();
      // (Nothing has come for seconds by then. It may come back, but a new one is there as soon.)
      if (pc.connectionState === 'disconnected') waits = setTimeout(gone, 500);
    };
    probe.channel.onclose = gone;
    return way;
  }

  /** A channel of its own to the computer: the packets', or a connection to its control port. */
  channel(way, packets) {
    const c = way.pc.createDataChannel('', packets ? { negotiated: true, id: PACKETS, ordered: false, maxRetransmits: 0 } : { negotiated: true, id: way.next++ });
    c.binaryType = 'arraybuffer';
    return c;
  }

  /** The session is over. */
  leave() {
    if (!this.way) return this.close();
    this.way.lost = null;
    this.rest = setTimeout(() => this.close(), KEPT_MS);
  }

  close() {
    clearTimeout(this.rest);
    this.stop?.abort();
    if (this.way) {
      this.way.lost = null;
      this.way.gone = true;
      this.way.pc.close();
    }
    this.way = null;
  }
}
