import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AudioLines, Info, Mic, MicOff, Moon, Play, ShieldCheck, Square, Sun, TriangleAlert } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { ConfidenceMeter } from "@/components/ConfidenceMeter";
import { HowItWorks } from "@/components/HowItWorks";
import { ProblemAlert, type Problem } from "@/components/ProblemAlert";
import { Spectrogram, type SpectrogramHandle } from "@/components/Spectrogram";
import { Engine, EngineError, type DetectorState, type Source } from "@/lib/engine";
import { cn } from "@/lib/utils";

const REPO = "https://github.com/JoulesSpace/acoustic-drone-detection";

type Clip = {
  id: string;
  file: string;
  title: string;
  description: string;
  class: string;
  expected: string;
  true_bpf_hz: number | null;
  blades: number | null;
};

const IDLE_STATE: DetectorState = { confidence: 0, alarm: false, bpfHz: NaN, thresholdOn: 0.6, thresholdOff: 0.45 };

/** Glue a number to its unit with a non-breaking space ("210 m" never splits). */
const glue = (text: string) => text.replace(/(\d) (m|dB|Hz|kHz|s|rpm)\b/g, "$1 $2");

/** Microphone silent this long (ms) counts as "no signal". */
const SILENCE_MS = 2000;

/** What the browser can do, checked once on load. */
const SUPPORT = {
  audio: typeof window !== "undefined" && "AudioWorkletNode" in window,
  wasm: typeof WebAssembly === "object",
  mic: typeof navigator !== "undefined" && !!navigator.mediaDevices?.getUserMedia,
  secure: typeof window !== "undefined" && window.isSecureContext,
};

export default function App() {
  const specRef = useRef<SpectrogramHandle>(null);
  const latest = useRef<DetectorState>(IDLE_STATE);
  const [det, setDet] = useState<DetectorState>(IDLE_STATE);
  const [source, setSource] = useState<Source>({ kind: "idle" });
  const [pending, setPending] = useState<string | null>(null);
  const [clips, setClips] = useState<Clip[] | null>(null);
  const [problem, setProblem] = useState<Problem | null>(null);
  const [silent, setSilent] = useState(false);
  const [threeBlades, setThreeBlades] = useState(false);
  const [tab, setTab] = useState("examples");
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));

  const engine = useMemo(
    () =>
      new Engine(
        (spectra, frames, state) => {
          specRef.current?.push(spectra, frames, state.bpfHz);
          latest.current = state;
        },
        () => setSource({ kind: "idle" }),
      ),
    [],
  );

  // Readouts refresh at ~12 Hz; the spectrogram draws on its own rAF loop.
  useEffect(() => {
    const t = setInterval(() => {
      setDet(latest.current);
      const now = performance.now();
      setSilent(now - engine.startedAt > SILENCE_MS && now - engine.lastSignalAt > SILENCE_MS);
    }, 80);
    return () => clearInterval(t);
  }, [engine]);

  const loadClips = useCallback(() => {
    setClips(null);
    fetch(`${import.meta.env.BASE_URL}examples/manifest.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((m: { clips: Clip[] }) => setClips(m.clips))
      .catch(() => setClips([]));
  }, []);

  useEffect(() => {
    loadClips();
    return () => engine.stop();
  }, [engine, loadClips]);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("dark", dark);
    root.classList.toggle("light", !dark);
  }, [dark]);

  const stop = useCallback(() => {
    engine.stop();
    setSource({ kind: "idle" });
  }, [engine]);

  const engineProblem = useCallback((e: unknown, retry: () => void): Problem => {
    if (e instanceof EngineError && e.kind === "wasm") {
      return {
        title: "The detector could not load.",
        action: "Reload the page. If it keeps failing, an extension or policy may be blocking WebAssembly.",
        button: { label: "Reload page", onClick: () => location.reload() },
        detail: e.message,
      };
    }
    if (e instanceof EngineError && e.kind === "worklet") {
      return {
        title: "The audio capture module could not start.",
        action: "Try again. If it keeps failing, use a recent Chrome, Edge, Firefox or Safari.",
        button: { label: "Try again", onClick: retry },
        detail: e.message,
      };
    }
    return {
      title: "Something went wrong while starting the audio.",
      action: "Try again.",
      button: { label: "Try again", onClick: retry },
      detail: e instanceof Error ? e.message : String(e),
    };
  }, []);

  const startMic = useCallback(async () => {
    if (pending) return;
    setProblem(null);
    setPending("mic");
    try {
      await engine.startMic();
      setSource({ kind: "mic" });
    } catch (e) {
      setSource({ kind: "idle" });
      const name = e instanceof DOMException ? e.name : "";
      if (name === "NotAllowedError" || name === "SecurityError") {
        setProblem({
          title: "Microphone access is blocked.",
          action: "Allow the microphone in the site settings (the icon left of the address), then try again.",
          button: { label: "Try again", onClick: () => void startMic() },
        });
      } else if (name === "NotFoundError" || name === "OverconstrainedError") {
        setProblem({
          title: "No microphone was found.",
          action: "Connect or enable a microphone, then try again. The example clips work without one.",
          button: { label: "Try again", onClick: () => void startMic() },
        });
      } else if (name === "NotReadableError") {
        setProblem({
          title: "The microphone is busy or switched off.",
          action: "Close other apps that use it, check the system privacy settings, then try again.",
          button: { label: "Try again", onClick: () => void startMic() },
        });
      } else {
        setProblem(engineProblem(e, () => void startMic()));
      }
    } finally {
      setPending(null);
    }
  }, [engine, engineProblem, pending]);

  const play = useCallback(
    async (clip: Clip) => {
      if (pending) return;
      setProblem(null);
      setPending(clip.id);
      try {
        await engine.playExample(clip.id, `${import.meta.env.BASE_URL}examples/${clip.file}`);
        setSource({ kind: "example", id: clip.id });
        if (clip.blades) setThreeBlades(clip.blades === 3);
      } catch (e) {
        setSource({ kind: "idle" });
        setProblem(
          e instanceof EngineError
            ? engineProblem(e, () => void play(clip))
            : {
                title: `The clip "${clip.title}" could not be played.`,
                action: "Check the connection and try again.",
                button: { label: "Try again", onClick: () => void play(clip) },
                detail: e instanceof Error ? e.message : String(e),
              },
        );
      } finally {
        setPending(null);
      }
    },
    [engine, engineProblem, pending],
  );

  const activeClip = source.kind === "example" ? clips?.find((c) => c.id === source.id) : undefined;
  const live = source.kind !== "idle";
  const blades = threeBlades ? 3 : 2;
  const bpf = det.bpfHz;
  const hasBpf = Number.isFinite(bpf);
  const status = !live && det.confidence === 0 ? "idle" : det.alarm ? "alarm" : "clear";
  const unsupported = !SUPPORT.audio || !SUPPORT.wasm;

  return (
    <TooltipProvider>
      <div className="mx-auto flex min-h-dvh max-w-6xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-10">
        <header className="flex flex-col gap-3">
          <div className="flex items-start justify-between gap-4">
            <div className="flex flex-col gap-1">
              <span className="section-label">Acoustic drone detection / live demo</span>
              <h1 className="text-2xl font-semibold tracking-tight text-balance sm:text-3xl">
                Listen for drones, in your browser
              </h1>
            </div>
            <Button
              variant="ghost"
              size="icon"
              aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
              onClick={() => setDark((d) => !d)}
            >
              {dark ? <Sun /> : <Moon />}
            </Button>
          </div>
          <p className="max-w-3xl text-sm leading-relaxed text-pretty text-muted-foreground sm:text-base">
            A training-free physics detector, written in Rust and compiled to WebAssembly, scores the sound for the
            steady harmonic tone of spinning rotor blades. The same code runs on an esp32-class microcontroller. All
            audio is processed on this device; nothing is uploaded.
          </p>
        </header>

        {unsupported && (
          <ProblemAlert
            problem={{
              title: "This browser cannot run the demo.",
              action: `It needs ${[!SUPPORT.wasm && "WebAssembly", !SUPPORT.audio && "AudioWorklet"].filter(Boolean).join(" and ")}. Open the page in a recent Chrome, Edge, Firefox or Safari.`,
            }}
          />
        )}

        <Card>
          <CardHeader className="flex-row items-center justify-between gap-3">
            <CardTitle>Input</CardTitle>
            {live && (
              <Badge variant="outline" className="min-w-0 gap-1.5">
                <span className="size-1.5 shrink-0 rounded-full bg-success" aria-hidden />
                <span className="truncate">
                  {source.kind === "mic" ? "Microphone live" : `Playing: ${activeClip?.title ?? ""}`}
                </span>
              </Badge>
            )}
          </CardHeader>
          <CardContent>
            <Tabs value={tab} onValueChange={setTab}>
              <TabsList className="w-full sm:w-fit">
                <TabsTrigger value="examples">
                  <AudioLines /> Example clips
                </TabsTrigger>
                <TabsTrigger value="mic">
                  <Mic /> Microphone
                </TabsTrigger>
              </TabsList>

              <TabsContent value="examples">
                {clips === null ? (
                  <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-5" aria-hidden>
                    {Array.from({ length: 5 }, (_, i) => (
                      <div key={i} className="h-11 rounded-md bg-muted sm:h-[52px]" />
                    ))}
                  </div>
                ) : clips.length === 0 ? (
                  <ProblemAlert
                    problem={{
                      title: "The example clips could not be loaded.",
                      action: "Check the connection and try again. The microphone tab works without them.",
                      button: { label: "Try again", onClick: loadClips },
                    }}
                  />
                ) : (
                  // Phones: one row per clip (title left, expectation right).
                  // From sm: tiles, five across from lg.
                  <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-5">
                    {clips.map((c) => {
                      const playing = activeClip?.id === c.id;
                      const starting = pending === c.id;
                      return (
                        <button
                          key={c.id}
                          onClick={() => (playing ? stop() : void play(c))}
                          aria-pressed={playing}
                          aria-describedby={`clip-${c.id}`}
                          className={cn(
                            "flex min-h-11 items-center justify-between gap-x-3 rounded-md border px-3 py-2 text-left sm:flex-col sm:items-stretch sm:justify-start sm:gap-0.5 outline-none transition-colors duration-150 focus-visible:ring-2 focus-visible:ring-ring",
                            playing ? "border-primary bg-accent" : "border-border hover:bg-muted",
                          )}
                        >
                          <span className="flex items-center gap-2 whitespace-nowrap text-sm font-medium">
                            {playing ? (
                              <Square className="size-3.5 shrink-0 text-primary" aria-hidden />
                            ) : (
                              <Play className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
                            )}
                            {c.title}
                          </span>
                          <span className="tabular whitespace-nowrap text-[11px] text-muted-foreground sm:pl-5.5">
                            {starting ? "loading..." : `expect ${c.expected}`}
                          </span>
                          <span id={`clip-${c.id}`} className="sr-only">
                            {glue(c.description)}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}
                <p className="mt-3 text-xs leading-relaxed text-pretty text-muted-foreground">
                  {activeClip ? (
                    <>
                      <span className="text-foreground">{activeClip.title}.</span> {glue(activeClip.description)}{" "}
                    </>
                  ) : null}
                  All clips are synthetic (4&nbsp;s, 16&nbsp;kHz), made with the repository's seeded drone and
                  hard-negative simulator. No recordings, no third-party datasets.
                </p>
              </TabsContent>

              <TabsContent value="mic">
                {!SUPPORT.secure ? (
                  <ProblemAlert
                    problem={{
                      title: "The microphone needs a secure page.",
                      action: "Open the https address of this page, or serve it from localhost.",
                      button: { label: "Use the example clips", onClick: () => setTab("examples") },
                    }}
                  />
                ) : !SUPPORT.mic ? (
                  <ProblemAlert
                    problem={{
                      title: "This browser offers no microphone access.",
                      action: "Use a recent Chrome, Edge, Firefox or Safari.",
                      button: { label: "Use the example clips", onClick: () => setTab("examples") },
                    }}
                  />
                ) : (
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
                    {source.kind === "mic" ? (
                      <Button variant="outline" onClick={stop} className="sm:w-fit">
                        <MicOff /> Stop microphone
                      </Button>
                    ) : (
                      <Button onClick={() => void startMic()} aria-busy={pending === "mic"} className="sm:w-fit">
                        <Mic /> {pending === "mic" ? "Waiting for permission..." : "Start microphone"}
                      </Button>
                    )}
                    <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
                      The browser asks for permission. Echo cancellation, noise suppression and auto gain stay off: they
                      remove the steady tones the detector looks for.
                    </p>
                  </div>
                )}
                {source.kind === "mic" && silent && (
                  <ProblemAlert
                    className="mt-3"
                    tone="neutral"
                    problem={{
                      title: "No sound is reaching the detector.",
                      action: "Check that the right microphone is selected and not muted in the system settings.",
                      button: { label: "Restart microphone", onClick: () => void startMic() },
                    }}
                  />
                )}
              </TabsContent>
            </Tabs>
            {problem && <ProblemAlert className="mt-3" problem={problem} />}
          </CardContent>
        </Card>

        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
          <Card className="min-w-0 self-start">
            <CardHeader>
              <CardTitle>Spectrogram</CardTitle>
            </CardHeader>
            <CardContent className="pt-3">
              <Spectrogram ref={specRef} bins={engine.bins} binHz={engine.binHz} className="h-64 w-full sm:h-80" />
              <p className="mt-3 text-xs leading-relaxed text-pretty text-muted-foreground">
                <span className="font-medium text-foreground">Figure 1.</span> Spectrogram of the input over the last
                8&nbsp;s, 50&nbsp;Hz to 4&nbsp;kHz on a log axis (1024-sample Hann frames at 16&nbsp;kHz, 32&nbsp;ms
                hop). Colour is level in dB above the running noise floor (cividis, 0 to 45&nbsp;dB). Blue dots trace
                the estimated blade-pass frequency f0; over the last 2&nbsp;s the thick line marks f0 and the thin
                lines its harmonics. A drone shows bright bands that sit on these lines.
              </p>
            </CardContent>
          </Card>

          {/* On phones the detector state comes first, right under the play buttons. */}
          <div className="order-first flex min-w-0 flex-col gap-6 lg:order-none">
            <Card>
              <CardHeader>
                <CardTitle>Detector state</CardTitle>
              </CardHeader>
              <CardContent className="flex flex-col gap-5">
                <div
                  role="status"
                  aria-live="polite"
                  className={cn(
                    "alarm-box flex items-center gap-3 rounded-md border px-3 py-3",
                    status === "alarm" ? "border-destructive bg-destructive/10" : "border-border bg-card",
                  )}
                >
                  {status === "alarm" ? (
                    <TriangleAlert className="size-5 shrink-0 text-destructive" aria-hidden />
                  ) : (
                    <ShieldCheck className="size-5 shrink-0 text-muted-foreground" aria-hidden />
                  )}
                  <div className="flex min-w-0 flex-col">
                    <span
                      className={cn(
                        "text-sm font-semibold uppercase tracking-wider",
                        status === "alarm" && "text-destructive",
                      )}
                    >
                      {status === "alarm" ? "Alarm: drone-like sound" : status === "idle" ? "Idle" : "No alarm"}
                    </span>
                    <span className="text-xs text-muted-foreground">
                      {status === "idle"
                        ? "Play an example or start the microphone."
                        : live
                          ? "Analysing about 31 frames per second."
                          : "Stopped. Showing the last state."}
                    </span>
                  </div>
                </div>

                <ConfidenceMeter
                  confidence={det.confidence}
                  alarm={det.alarm}
                  on={det.thresholdOn}
                  off={det.thresholdOff}
                />

                <Separator />

                <dl className="grid grid-cols-2 gap-x-4 gap-y-4">
                  <Readout
                    label="Blade-pass f0"
                    tip="How often a blade passes a fixed point: rotor rate times blade count. Harmonic product spectrum over 50-400 Hz, 0.5 s running median."
                    value={hasBpf ? bpf.toFixed(0) : "-"}
                    unit="Hz"
                    empty={hasBpf ? undefined : "no steady tone"}
                  />
                  <Readout
                    label="Rotor speed"
                    tip="RPM = 60 x f0 / blades, rounded to 10 rpm. The blade count cannot be heard from f0 alone, so set it below."
                    value={hasBpf ? (Math.round((60 * bpf) / blades / 10) * 10).toFixed(0) : "-"}
                    unit="rpm"
                    empty={hasBpf ? undefined : "needs f0"}
                  />
                </dl>
                <label className="flex cursor-pointer items-center justify-between gap-3 text-sm">
                  <span className="text-muted-foreground">
                    Propeller blades: <span className="tabular text-foreground">{blades}</span>
                  </span>
                  <span className="flex items-center gap-2 text-xs text-muted-foreground">
                    2
                    <Switch
                      checked={threeBlades}
                      onCheckedChange={setThreeBlades}
                      aria-label="Three-blade propellers"
                    />
                    3
                  </span>
                </label>
                {activeClip?.true_bpf_hz != null && (
                  <p className="tabular rounded-md bg-muted px-3 py-2 text-xs text-muted-foreground">
                    simulator truth: f0 {activeClip.true_bpf_hz.toFixed(1)}&nbsp;Hz, {activeClip.blades}-blade
                  </p>
                )}
              </CardContent>
            </Card>

            <Alert variant="info" role="note">
              <Info aria-hidden />
              <AlertTitle>Expected false alarms</AlertTitle>
              <AlertDescription className="text-xs text-muted-foreground">
                <p className="text-pretty">
                  This is a fixed physics rule, not a trained model. Anything steady and harmonic, such as fans,
                  engines, pumps or strong low-frequency rumble, also scores high. The repository benchmarks this rule
                  against learned detectors. It is a demo, not a safety system.
                </p>
              </AlertDescription>
            </Alert>
          </div>
        </div>

        <HowItWorks />

        <footer className="flex flex-col gap-2 border-t border-border pt-4 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between">
          <span className="text-pretty">
            Nothing leaves your browser: no uploads, no analytics, self-hosted fonts.
            {engine.micRate ? (
              <span className="tabular"> Microphone: {engine.micRate}&nbsp;Hz, resampled to 16&nbsp;kHz.</span>
            ) : null}
          </span>
          <span className="whitespace-nowrap">
            <a className="text-primary underline-offset-4 hover:underline" href={REPO}>
              Source on GitHub
            </a>{" "}
            · AGPL-3.0-or-later
          </span>
        </footer>
      </div>
    </TooltipProvider>
  );
}

function Readout({
  label,
  tip,
  value,
  unit,
  empty,
}: {
  label: string;
  tip: string;
  value: string;
  unit: string;
  empty?: string;
}) {
  return (
    <div className="flex flex-col gap-1">
      <dt>
        <Tooltip>
          <TooltipTrigger className="cursor-help text-xs text-muted-foreground underline decoration-dotted underline-offset-4">
            {label}
          </TooltipTrigger>
          <TooltipContent>{tip}</TooltipContent>
        </Tooltip>
      </dt>
      <dd className="flex flex-col gap-0.5">
        <span className="flex items-baseline gap-1">
          <span className="tabular text-2xl font-medium leading-none">{value}</span>
          <span className="tabular text-xs text-muted-foreground">{unit}</span>
        </span>
        {empty && <span className="text-[11px] text-muted-foreground">{empty}</span>}
      </dd>
    </div>
  );
}
