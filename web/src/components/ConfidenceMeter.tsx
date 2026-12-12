import { cn } from "@/lib/utils";

export type MeterLevel = "clear" | "near" | "alarm";

export function meterLevel(confidence: number, alarm: boolean, off: number): MeterLevel {
  if (alarm) return "alarm";
  return confidence >= off ? "near" : "clear";
}

const LABEL: Record<MeterLevel, string> = {
  clear: "Below threshold",
  near: "Near threshold",
  alarm: "Alarm",
};

const FILL: Record<MeterLevel, string> = {
  clear: "bg-muted-foreground/70",
  near: "bg-warning",
  alarm: "bg-destructive",
};

/**
 * Smoothed confidence as a horizontal bar with the two hysteresis thresholds
 * marked. Colour is never the only cue: the state is also written out.
 */
export function ConfidenceMeter({
  confidence,
  alarm,
  on,
  off,
}: {
  confidence: number;
  alarm: boolean;
  on: number;
  off: number;
}) {
  const level = meterLevel(confidence, alarm, off);
  const pct = Math.max(0, Math.min(1, confidence)) * 100;
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-sm text-muted-foreground">Smoothed confidence</span>
        <span className="tabular text-2xl font-medium leading-none">{confidence.toFixed(2)}</span>
      </div>
      <div
        className="relative h-3 w-full rounded-sm bg-muted"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={Number(confidence.toFixed(2))}
        aria-valuetext={`${confidence.toFixed(2)}, ${LABEL[level]}`}
        aria-label="Smoothed drone confidence"
      >
        <div
          className={cn("meter-fill absolute inset-0 origin-left rounded-sm", FILL[level])}
          style={{ transform: `scaleX(${pct / 100})` }}
        />
        <Tick at={off} label="off" />
        <Tick at={on} label="on" />
      </div>
      <div className="tabular relative h-4 text-[10px] text-muted-foreground">
        <span className="absolute left-0">0</span>
        <span className="absolute -translate-x-1/2" style={{ left: `${off * 100}%` }}>
          {off.toFixed(2)}
        </span>
        <span className="absolute -translate-x-1/2" style={{ left: `${on * 100}%` }}>
          {on.toFixed(2)}
        </span>
        <span className="absolute right-0">1</span>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs font-medium uppercase tracking-wider">
        <span aria-hidden className={cn("size-2.5 shrink-0 rounded-[2px]", FILL[level])} />
        <span
          className={cn(
            "whitespace-nowrap",
            level === "alarm" ? "text-destructive" : level === "near" ? "text-warning" : "text-muted-foreground",
          )}
        >
          {LABEL[level]}
        </span>
        <span className="font-normal normal-case tracking-normal text-muted-foreground">
          {level === "alarm"
            ? `clears after 0.5 s below ${off.toFixed(2)}`
            : level === "near"
              ? `alarms after 0.25 s at ${on.toFixed(2)} or more`
              : ""}
        </span>
      </div>
    </div>
  );
}

function Tick({ at, label }: { at: number; label: string }) {
  return (
    <div
      aria-hidden
      title={`${label} threshold`}
      className="absolute -inset-y-1 w-px bg-foreground/70"
      style={{ left: `${at * 100}%` }}
    />
  );
}
