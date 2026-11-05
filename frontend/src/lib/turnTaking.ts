// Interruption Manager rules: what the user's words mean while SENRA talks.
//
//   echo         — SENRA's own voice picked up by the mic       → ignore
//   backchannel  — "mhm", "yeah", "right" while listening        → keep talking
//   interrupt    — "wait", "hold on", or a real sentence         → stop and listen
//   unsure       — one or two other words                        → duck the voice, wait for more

export type Verdict = 'echo' | 'backchannel' | 'interrupt' | 'unsure'

const BACKCHANNEL = /^(?:(?:hmm+|hm+|mm+|mhm+|uh[- ]?huh|uh+|um+|ah+|oh+|yeah|yep|yes|right|okay|ok|sure|i see|got it|cool|nice|wow|true|exactly|go on)[\s.,!?]*)+$/i
const FILLER = /^(?:(?:hmm+|hm+|mm+|mhm+|uh[- ]?huh|uh+|um+|ah+|oh+)[\s.,!?]*)+$/i
const INTERRUPT = /\b(wait|stop|hold on|hang on|no no|sorry|actually|excuse me|listen|senra|pause|one sec(?:ond)?|that's not|not what i)\b/i

const words = (t: string) => t.toLowerCase().replace(/[^\p{L}\p{N}'\s]/gu, ' ').split(/\s+/).filter(Boolean)

/** Does the recognised text mostly repeat what SENRA itself is saying? */
export function isEcho(heard: string, said: string): boolean {
  const h = words(heard)
  if (h.length === 0 || !said) return false
  const s = new Set(words(said))
  const hits = h.filter((w) => s.has(w)).length
  return h.length >= 2 ? hits / h.length >= 0.7 : false
}

export const isBackchannel = (t: string) => BACKCHANNEL.test(t.trim())
/** Pure hesitation sounds — not worth a reply even when SENRA is quiet. */
export const isFiller = (t: string) => FILLER.test(t.trim())

export function classify(heard: string, said: string): Verdict {
  if (isEcho(heard, said)) return 'echo'
  if (isBackchannel(heard)) return 'backchannel'
  if (INTERRUPT.test(heard) || words(heard).length >= 3) return 'interrupt'
  return 'unsure'
}
