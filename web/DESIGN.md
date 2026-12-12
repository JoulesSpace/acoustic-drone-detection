# Web demo design: "lab notebook"

The page is a research instrument, not a product landing page. It should read
like a figure in a paper: quiet surfaces, thin rules, one accent colour, numbers
in a monospace face, and a written caption under the spectrogram. The colours
match the repository figures (`benchmarks/style.py`) so a screenshot sits next
to a benchmark plot without a visual jump.

Product read: a single-screen live instrument for a curious visitor at standard
density, one streaming data source at about 31 frames per second, informational
consequence (nothing is saved or sent), built on shadcn/ui with house tokens.

## Tokens

Implemented as shadcn CSS variables in `src/globals.css`. Light is the default;
dark applies through the `.dark` class (set before first paint from
`prefers-color-scheme`, or `?theme=dark|light`) and, without JavaScript,
through the media query.

| Token | Light | Dark | Use |
|---|---|---|---|
| `--background` | `#fbfaf7` warm paper | `#121212` | page |
| `--foreground` | `#191919` ink | `#efefef` | text, comb lines |
| `--card` / `--card-foreground` | `#ffffff` / `#191919` | `#191919` / `#efefef` | panels |
| `--muted` | `#f2f0eb` | `#222222` | tracks, empty plot area, tab list |
| `--muted-foreground` | `#666666` | `#9c9c9c` | secondary text, axis labels |
| `--border` / `--input` | `#e2dfd8` | `#303030` | hairlines |
| `--primary` | `#1f6fd1` | `#4a95ef` | the one accent: f0, links, focus |
| `--accent` / `--accent-foreground` | `#eef4fc` / `#1f4f8f` | `#1b2a3d` / `#cfe2fb` | selected clip, info note |
| `--destructive` | `#d93a3b` | `#eb6263` | alarm only |
| `--success` | `#138a36` | `#22b04a` | "live" dot |
| `--warning` | `#c98a00` | `#d9a21b` | meter near threshold |
| `--ring` | `#1f6fd1` | `#4a95ef` | focus ring |
| `--radius` | `0.375rem` | | restrained corners |

`--primary` is figure slot 1 (`#257de0`) deepened so text on paper passes
contrast. `--series-1..8` carry `SLOTS_LIGHT` / `SLOTS_DARK` from
`benchmarks/style.py` unchanged, for any future series colours.

## Data colours

- **Spectrogram:** cividis, built from an 11-anchor LUT in `src/lib/cividis.ts`.
  It is perceptually uniform and readable with colour-vision deficiency. The
  same map is used in both themes, because it encodes data, not chrome. The
  level is dB above a running noise floor (the 40th percentile of each column
  minus 3 dB, smoothed over about 0.5 s), over a 45 dB range. Quiet and
  broadband noise stay dark in both themes and only tones that rise above the
  floor turn bright; a peak-relative scale washed broadband noise out to
  yellow. A thin colour bar with dB ticks sits in the right margin.
- **Harmonic comb:** thin ink-coloured lines at 60% opacity over the most recent
  2 s, each on a faint paper-coloured halo so it stays visible on both ends of
  the colormap. A harmonic closer than 9 px to the previous drawn line is
  skipped, so the high harmonics of a low f0 do not merge into a grey band. The fundamental is a thicker `--primary` line with a mono label
  chip. Dots in `--primary` trace f0 over the visible history.
- **Alarm panel:** a tinted panel (`--destructive` border, 10% fill, text in
  `--destructive`), not a solid red block: clear at a glance without shouting
  over the figure.
- **Confidence meter:** neutral grey below the off threshold, `--warning` near
  threshold, `--destructive` only while the alarm is on. A swatch plus a written
  state ("Below threshold", "Near threshold", "Alarm") always sits next to the
  colour, and both thresholds are drawn as ticks with their values.

## Type

IBM Plex Sans for UI, IBM Plex Mono for every number (Hz, rpm, confidence, axis
ticks), with tabular figures. Both are self-hosted through `@fontsource`, latin
subset only, so the page makes no third-party request. Section labels are small
caps with wide tracking ("INPUT", "SPECTROGRAM", "DETECTOR STATE", "HOW IT
WORKS"), like figure panel headings. Values and units are glued with
non-breaking spaces.

## Layout

- Mobile first. One column on phones, in task order: input, detector state,
  spectrogram, notes. From `lg` (1024 px) the spectrogram takes the flexible
  column and the detector state a fixed 340 px pane beside it.
- Thin borders, no shadows, no gradients. Cards are panels (input, figure,
  state, method), never list-item wrappers.
- The spectrogram is a canvas pair: a 250 x 240 cividis image stretched by CSS
  (8 s at a 32 ms hop, log frequency 50 Hz to 4 kHz) and a device-pixel overlay
  for axes, comb and labels. No chart library.
- The spectrogram carries a caption written like a figure caption ("Figure 1.
  ...") that states the frame size, hop, axis range, colour scale and what the
  overlay marks.

## States

Every region has its non-happy states, each written as what happened, what to
do, and one button (`src/components/ProblemAlert.tsx`):

| Situation | Message and action |
|---|---|
| Browser lacks WebAssembly or AudioWorklet | page-level notice naming the missing feature, use a recent browser |
| Page not served over https/localhost | microphone tab explains, button switches to the example clips |
| No `getUserMedia` | same, with the example clips as the way forward |
| Microphone permission denied | where to allow it, "Try again" |
| No microphone / device busy | what to check, "Try again" |
| Microphone live but silent for 2 s | "No sound is reaching the detector", "Restart microphone" |
| wasm failed to load | "Reload page", raw error folded under Details |
| Worklet failed to load | "Try again", raw error under Details |
| Example manifest or clip failed | "Try again"; the microphone still works |
| Clips loading | placeholder tiles with the real tile size |
| Idle, before any input | detector panel says what to do first |
| Stopped | last state kept and labelled "Stopped. Showing the last state." |
| No steady tone | f0 and rpm read "-" with a short reason under the value |

Controls are never disabled. While a source starts, the control shows progress
in its own label ("Waiting for permission...", "loading...") and a second press
is ignored.

## Motion

Feedback only. The meter fill eases toward each new value with a transform
(`scaleX`, 160 ms, ease-out `cubic-bezier(0.23, 1, 0.32, 1)`), so it never
animates layout. The alarm panel crossfades its colours in 180 ms. The
spectrogram scrolls because time passes, not as decoration. Under
`prefers-reduced-motion: reduce` all transitions are off; content still updates.

## Accessibility

Tabs, switch and tooltips are Radix primitives (keyboard and ARIA handled).
The meter is a `role="meter"` with a text value, the detector state a polite
live region, the spectrogram a labelled `role="img"`. Every icon-only control
has an `aria-label`; clip buttons expose their description through
`aria-describedby` and their playing state through `aria-pressed`. Focus is
shown with `:focus-visible` rings in `--ring`. Definitions in tooltips are also
written out in the "How it works" panel, so touch users lose nothing.
