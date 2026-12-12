import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const STEPS: { title: string; body: string }[] = [
  {
    title: "Capture",
    body: "An AudioWorklet takes the microphone (or the example clip) as mono blocks. The Rust detector, compiled to WebAssembly, resamples them to 16 kHz with a windowed-sinc filter.",
  },
  {
    title: "Spectrum",
    body: "Every 32 ms a 1024-sample frame (64 ms) is Hann-windowed and transformed with a real FFT, giving 512 bins of 15.6 Hz.",
  },
  {
    title: "Score",
    body: "Three cheap features: spectral flatness, spectral entropy and the share of energy in 100-400 Hz. A fixed logistic rule maps them to a drone-likeness score. No training and no weights: tonal, harmonic, in-band sound scores high, broadband noise low.",
  },
  {
    title: "Alarm",
    body: "The score is smoothed (EMA, about 0.3 s). The alarm turns on after 0.25 s at or above 0.60 and off after 0.5 s below 0.45. This hysteresis keeps it from flickering.",
  },
  {
    title: "Blade-pass and RPM",
    body: "A harmonic product spectrum over 50-400 Hz finds the fundamental f0 whose multiples carry the most energy, with an octave check and a 0.5 s running median. It is reported only while the confidence is at or above the alarm-off threshold. Rotor RPM = 60 x f0 / blades.",
  },
];

export function HowItWorks() {
  return (
    <Card>
      <CardHeader>
        <CardTitle>How it works</CardTitle>
      </CardHeader>
      <CardContent>
        <ol className="grid gap-x-6 gap-y-5 sm:grid-cols-2 lg:grid-cols-5">
          {STEPS.map((s, i) => (
            <li key={s.title} className="flex flex-col gap-1.5">
              <span className="flex items-baseline gap-2 text-sm font-medium">
                <span className="tabular text-xs text-primary">{String(i + 1).padStart(2, "0")}</span>
                {s.title}
              </span>
              <p className="text-xs leading-relaxed text-muted-foreground">{s.body}</p>
            </li>
          ))}
        </ol>
        <p className="mt-5 text-xs leading-relaxed text-muted-foreground">
          The detector is the <span className="tabular text-foreground">drone-edge</span> crate: no_std,
          allocation-free, and the same code cross-compiles to a bare-metal RISC-V microcontroller. The browser wrapper
          is <span className="tabular text-foreground">drone-wasm</span>.
        </p>
      </CardContent>
    </Card>
  );
}
