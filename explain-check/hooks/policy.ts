// Pure decision logic for explain-check: which turns count as explanations,
// when to ask, and how to read the dialog's answer. No `$` in here, so the
// tests can exercise it directly.

export const DAY_MS = 86_400_000

export type Settings = {
  minChars: number
  minGapMs: number
  maxPerDay: number
  baseRate: number
  technicalBoost: number
  jargonBoost: number
}

// Any kind of reply can be asked about, with technical ones favoured: a reply
// after tool use (code changes, commands, lookups) is asked 0.55 to 0.75 of
// the time, any other reply 0.4 to 0.6 by default (more for jargon-heavy ones either
// way). The gap and the daily ceiling only stop it from asking too much at once.
export const DEFAULTS: Settings = {
  minChars: 500,
  minGapMs: 5 * 60_000,
  maxPerDay: 40,
  baseRate: 0.4,
  technicalBoost: 0.15,
  jargonBoost: 0.2,
}

// What the menu bar app writes to data/knobs.json. Any missing or bad value
// keeps its default, and every value is clamped to the slider's range.
export type Knobs = {
  askChance: number      // 0..1, chance a long non-technical reply is asked about
  ratingShare: number    // 0..1, share of checks that are the 1-5 rating
  minGapMinutes: number  // 0..60, quiet time after a check
  maxPerDay: number      // 1..100
  paused: boolean
}

export const KNOB_DEFAULTS: Knobs = {
  askChance: DEFAULTS.baseRate,
  ratingShare: 0.5,
  minGapMinutes: DEFAULTS.minGapMs / 60_000,
  maxPerDay: DEFAULTS.maxPerDay,
  paused: false,
}

export function readKnobs(raw: string | undefined): Knobs {
  let j: Record<string, unknown> = {}
  try {
    const parsed = raw ? JSON.parse(raw) : {}
    if (parsed && typeof parsed === 'object') j = parsed as Record<string, unknown>
  } catch {}
  const num = (k: keyof Knobs, lo: number, hi: number): number => {
    const v = j[k]
    return typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : (KNOB_DEFAULTS[k] as number)
  }
  return {
    askChance: num('askChance', 0, 1),
    ratingShare: num('ratingShare', 0, 1),
    minGapMinutes: num('minGapMinutes', 0, 60),
    maxPerDay: Math.round(num('maxPerDay', 1, 100)),
    paused: j.paused === true,
  }
}

export function settingsFrom(k: Knobs): Settings {
  return { ...DEFAULTS, baseRate: k.askChance, minGapMs: k.minGapMinutes * 60_000, maxPerDay: k.maxPerDay }
}

export type Throttle = {
  lastAskAt: number
  day: number
  asksToday: number
  skipStreak: number
  paused: boolean
}

export const FRESH: Throttle = { lastAskAt: 0, day: 0, asksToday: 0, skipStreak: 0, paused: false }

// Tools that change files: a turn that used one was actual coding.
export const EDIT_TOOLS = new Set(['Edit', 'MultiEdit', 'Write', 'NotebookEdit'])

// Any substantial message is worth asking about, whatever the task was:
// coding, other technical work, or plain conversation. Technical turns are
// only favoured by `askProbability`, never required. Whether the message
// actually explains anything is left to the splitter model, which returns no
// points for pure status reports. Short replies that are mostly a question
// back to the user are not explanations.
export function isExplanation(answer: string, s: Settings = DEFAULTS): boolean {
  const text = answer.trim()
  if (text.length < s.minChars) return false
  if (text.length < 800 && text.endsWith('?')) return false
  return true
}

// 0..1: how dense the message is in things this user tends to trip on
// (code identifiers, acronyms, symbols, unexplained numbers).
export function jargonScore(answer: string): number {
  const backticks = (answer.match(/`[^`\n]+`/g) ?? []).length
  const acronyms = (answer.match(/\b[A-Z]{2,6}s?\b/g) ?? []).length
  const symbols = (answer.match(/[α-ωΑ-Ω†‡≤≥≈±∑√]/g) ?? []).length
  const identifiers = (answer.match(/\b[a-z]+(?:_[a-z0-9]+)+\b|\b[a-z]+[A-Z][A-Za-z]+\b/g) ?? []).length
  const decimals = (answer.match(/\b\d+\.\d+\b/g) ?? []).length
  const per1k = ((backticks + acronyms + symbols + identifiers + decimals) * 1000) / Math.max(answer.length, 1)
  return Math.min(1, per1k / 15)
}

// A new day clears the count and the skip streak, so a bad day of skipping
// never silences the checks for good.
export function rollDay(t: Throttle, now: number): Throttle {
  const day = Math.floor(now / DAY_MS)
  return day === t.day ? t : { ...t, day, asksToday: 0, skipStreak: 0 }
}

// Each skip in a row doubles the gap (capped at 8x) and halves the chance,
// so dismissing the dialog makes it back off on its own.
export function askProbability(jargon: number, technical: boolean, t: Throttle, s: Settings = DEFAULTS): number {
  const p = s.baseRate + (technical ? s.technicalBoost : 0) + s.jargonBoost * jargon
  return p / 2 ** Math.min(t.skipStreak, 3)
}

export function shouldAsk(now: number, t: Throttle, jargon: number, technical: boolean, roll: number, s: Settings = DEFAULTS): boolean {
  const cur = rollDay(t, now)
  if (cur.paused) return false
  if (cur.asksToday >= s.maxPerDay) return false
  if (now - cur.lastAskAt < s.minGapMs * 2 ** Math.min(cur.skipStreak, 3)) return false
  return roll < askProbability(jargon, technical, cur, s)
}

// Taken when a check is scheduled, not when it closes, so a second session
// (or the next turn) cannot schedule another one while this one is open.
export function reserve(t: Throttle, now: number): Throttle {
  const cur = rollDay(t, now)
  return { ...cur, lastAskAt: now, asksToday: cur.asksToday + 1 }
}

export function settle(t: Throttle, skipped: boolean): Throttle {
  return { ...t, skipStreak: skipped ? t.skipStreak + 1 : 0 }
}

// The dialog joins picked labels with commas, so labels must not hold any.
export function cleanLabel(raw: string): string {
  const one = raw.replace(/[\n\r]+/g, ' ').replace(/,/g, ' -').replace(/\s+/g, ' ').trim()
  return one.length > 80 ? one.slice(0, 77).trimEnd() + '...' : one
}

export const NONE = 'None of it really'

// The dialog takes at most 4 options and refuses more outright (the refusal
// used to be recorded as a dismissal). NONE takes one of them; closing the
// dialog with Esc is the way to skip, so no option is spent on that.
export const MAX_POINTS = 4 - 1

// Reads the splitter model's reply: a JSON array of strings, possibly wrapped
// in prose or a code fence. An explicit empty array means the message has
// nothing worth checking, so nothing is asked. An unreadable reply falls back
// to the message's own first lines only when `allowFallback` (a manual check);
// an automatic check would otherwise ask about whatever the opening lines say.
export function parsePoints(reply: string | undefined, answer: string, allowFallback = true): string[] {
  let points: string[] | null = null
  const match = reply?.match(/\[[\s\S]*\]/)
  if (match) {
    try {
      const arr = JSON.parse(match[0])
      if (Array.isArray(arr)) points = arr.filter((x): x is string => typeof x === 'string')
    } catch {}
  }
  if (points === null) points = allowFallback ? fallbackPoints(answer) : []
  const seen = new Set<string>()
  return points
    .map(cleanLabel)
    .filter(p => p.length > 0 && p !== NONE && !seen.has(p) && seen.add(p))
    .slice(0, MAX_POINTS)
}

function fallbackPoints(answer: string): string[] {
  return answer
    .split('\n')
    .map(l => l.replace(/^[#>*\-\d.)\s]+/, '').replace(/\*\*/g, '').trim())
    .filter(l => l.length > 15 && !l.startsWith('|') && !l.startsWith('```'))
    .slice(0, 3)
}

export type Reading = { understood: string[]; notUnderstood: string[]; none: boolean; other: string }

// `answer` is what `$.ui.ask` resolved: picked labels comma-joined, and/or the
// text typed under "Other".
export function readAnswer(answer: string, points: string[]): Reading {
  if (answer.trim() === '') return { understood: [], notUnderstood: points, none: true, other: '' }
  let rest = answer
  const picked = new Set<string>()
  for (const label of [...points, NONE].sort((a, b) => b.length - a.length)) {
    if (rest.includes(label)) {
      picked.add(label)
      rest = rest.replace(label, '')
    }
  }
  const other = rest.replace(/(^[\s,]+)|([\s,]+$)/g, '').replace(/,(\s*,)+/g, ',').trim()
  const none = picked.has(NONE)
  return {
    understood: none ? [] : points.filter(p => picked.has(p)),
    notUnderstood: none ? points : points.filter(p => !picked.has(p)),
    none,
    other,
  }
}

export const SPLIT_SYSTEM = `An AI assistant sent the reader the message below, in reply to the reader's request. The reader will be shown your labels and tick the ones they understood, so pick only the parts a reader could plausibly fail to understand.

Stay inside what the reader asked for:
- The FIRST label names the direct answer to their request, phrased from the request itself (request "how does X pick a server?" -> "How X picks a server").
- Any other label must be a step or term that answer cannot be understood without.
- No label may start with "Why" unless the request itself asked why.
- Never ask about rationale, background, alternatives or side points the message added beyond the request. One label is fine; labels about things they never wanted to know are worse than none.

First decide whether the message EXPLAINS anything: the reasoning behind a change, how some mechanism works, what a result or number means, a term or symbol the reader has to know, or a trade-off between options. Reporting state does not count, even when it is about technical things: where something is, what another session did, which files changed, that a process is or is not running, which command to run, what to do next. Examples that get []: "resume the other session with this command; it had started a training run that is no longer running", "the run finished and the commit is pushed", "waiting on your answer". If the message explains nothing, reply with [] and nothing else. Most messages that only report or hand off get [].

Otherwise list 1 to 3 of them. Each label NAMES the part without restating its content, so that reading the label alone gives nothing away:
- Good: "How the cache key is built now", "What ρ ≤ 0.80 means for the results", "The trade-off between LoRA and full fine-tuning"
- Request "what does the retry wrapper do?": good "What the retry wrapper does", "What exponential backoff means here"; bad "Why backoff beats fixed delays" (rationale nobody asked for)
- Bad: "The cache key now includes the user id" (restates it: anyone can tick it), "Agent moved to another session" (logistics), "Why the training run stopped" when the message only says that it stopped (nothing explained)

Rules:
- At most 12 words per label. No commas.
- Keep the message's own key terms, names, symbols and numbers exactly as written. Do not define or explain them.
- Reply with a JSON array of strings only.`
