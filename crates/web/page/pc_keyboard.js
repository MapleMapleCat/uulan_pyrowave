// 电脑键盘: a computer's keyboard on a phone's screen. Where its keys are comes from the core
// (crates/core/src/pc_keyboard.rs), as for the apps' PcKeyboardView.kt and PCKeyboardView.swift.

import { el } from './dom.js';

/** A modifier held longer than this was held, not tapped. */
const TAP = 300;
/** As a computer repeats a key that is held down. */
const REPEAT_AFTER = 400, REPEAT_EVERY = 40;

/** The keys of the keyboard bar. A modifier that is only tapped stays down until the next key; tapped
 * once more it goes up, which is that key pressed alone. One held under a finger (电脑键盘) is down for
 * as long as that, whatever is pressed meanwhile, as on a real keyboard.
 * (As the apps' HeldModifiers.) */
export class HeldModifiers {
  /** `send(sc, down)`; `changed()`: `held` did. */
  constructor(send, changed) {
    Object.assign(this, { send, changed });
    /** The modifiers that are down over there. */
    this.held = new Set();
    /** Those under a finger now: {at, wasHeld, used}. */
    this.fingers = new Map();
    /** Those tapped earlier that a key has gone with: they go up with it, or before the next one. */
    this.spent = new Set();
  }

  modifierDown(sc) {
    if (this.fingers.has(sc)) return;
    const wasHeld = this.held.has(sc);
    this.fingers.set(sc, { at: performance.now(), wasHeld, used: false });
    if (wasHeld) return;
    this.held.add(sc);
    this.send(sc, true);
    this.changed();
  }

  /** `cancelled`: the browser took the finger away; it was no tap. */
  modifierUp(sc, cancelled = false) {
    const f = this.fingers.get(sc);
    if (!f) return;
    this.fingers.delete(sc);
    const tapped = !cancelled && !f.used && performance.now() - f.at < TAP;
    if (!tapped || f.wasHeld) this.lift([sc]);
  }

  keyDown(sc) {
    this.lift([...this.spent]);
    for (const f of this.fingers.values()) f.used = true;
    for (const m of this.held) if (!this.fingers.has(m)) this.spent.add(m);
    this.send(sc, true);
  }

  keyUp(sc) {
    this.send(sc, false);
    this.lift([...this.spent]);
  }

  /** Held down, a key comes again and again. */
  keyAgain(sc) {
    this.send(sc, true);
  }

  toggle(sc) {
    this.modifierDown(sc);
    this.modifierUp(sc);
  }

  press(sc) {
    this.keyDown(sc);
    this.keyUp(sc);
  }

  /** All that no finger is on. */
  release() {
    this.lift([...this.held]);
  }

  lift(codes) {
    for (const sc of codes) this.spent.delete(sc);
    const up = codes.filter((sc) => this.held.has(sc) && !this.fingers.has(sc));
    for (const sc of up) {
      this.held.delete(sc);
      this.send(sc, false);
    }
    if (up.length) this.changed();
  }
}

/** Its keys, in the shape that fits the window. Every finger works the key it is on, also while
 * another one is on the picture (Ctrl held, and a click). */
export class PcKeyboard {
  /** `keys`: the HeldModifiers; `buzz()`. */
  constructor(keys, buzz) {
    Object.assign(this, { keys, buzz });
    this.box = el('div', { class: 'pc' });
    this.block = null;
    /** The key under each finger, by pointer. */
    this.fingers = new Map();
    /** By element: {key, main, other}. */
    this.caps = new Map();
    this.box.addEventListener('pointerdown', (e) => {
      // (Nor may it take the focus, or start a long press of the browser's.)
      e.preventDefault();
      const cap = this.caps.get(e.target);
      if (!cap || [...this.fingers.values()].includes(cap)) return;
      this.fingers.set(e.pointerId, cap);
      cap.e.classList.add('down');
      this.press(cap.key);
    });
    // A finger stays with the key it came down on, wherever it slides.
    for (const t of ['pointerup', 'pointercancel']) this.box.addEventListener(t, (e) => this.up(e.pointerId, t === 'pointercancel'));
    this.box.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  /** `layout`: {wide, tall}, each {units, rows}. */
  show(layout) {
    const block = innerWidth >= 600 ? layout.wide : layout.tall;
    if (block === this.block) return;
    this.letGo();
    this.block = block;
    this.caps.clear();
    this.box.classList.toggle('wide', block === layout.wide);
    this.box.style.setProperty('--units', block.units);
    this.box.replaceChildren(...block.rows.map((row) => el('div', {}, ...row.map((key) => {
      const main = el('b', { class: key.label.length > 1 ? (key.width > 1 ? 'word' : 'word narrow') : '' }, key.label), other = key.shift && el('small', {}, key.shift);
      const e = el('div', { class: key.types ? 'types' : '', role: 'button', 'aria-label': key.label }, el('i', {}, main, other));
      e.style.width = `${(100 * key.width) / block.units}%`;
      this.caps.set(e, { e, key, main, other });
      return e;
    }))));
    this.mark();
  }

  /** Which modifiers are down, and what the keys type with them. */
  mark() {
    const held = this.keys.held, shift = held.has(0x2a) || held.has(0x36);
    for (const { e, key, main, other } of this.caps.values()) {
      if (key.modifier) e.setAttribute('aria-pressed', held.has(key.code));
      if (!other) continue;
      main.textContent = shift ? key.shift : key.label;
      other.textContent = shift ? key.label : key.shift;
    }
  }

  press(key) {
    this.buzz();
    if (key.modifier) return this.keys.modifierDown(key.code);
    this.keys.keyDown(key.code);
    this.rest();
    if (!key.repeats) return;
    const again = () => {
      this.keys.keyAgain(key.code);
      this.timer = setTimeout(again, REPEAT_EVERY);
    };
    [this.repeating, this.timer] = [key, setTimeout(again, REPEAT_AFTER)];
  }

  up(id, cancelled) {
    const cap = this.fingers.get(id);
    if (!cap) return;
    this.fingers.delete(id);
    cap.e.classList.remove('down');
    if (this.repeating === cap.key) this.rest();
    if (cap.key.modifier) this.keys.modifierUp(cap.key.code, cancelled);
    else this.keys.keyUp(cap.key.code);
  }

  rest() {
    clearTimeout(this.timer);
    this.repeating = null;
  }

  /** Lifts every key: the keyboard goes away. */
  letGo() {
    for (const id of [...this.fingers.keys()]) this.up(id, true);
  }
}
