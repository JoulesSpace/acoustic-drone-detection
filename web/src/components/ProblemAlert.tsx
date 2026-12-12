import { CircleAlert, TriangleAlert } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";

/** A problem in three parts: what happened, what to do, one button. */
export type Problem = {
  title: string;
  action: string;
  button?: { label: string; onClick: () => void };
  /** Raw browser error text, folded away. */
  detail?: string;
};

export function ProblemAlert({
  problem,
  tone = "error",
  className,
}: {
  problem: Problem;
  tone?: "error" | "neutral";
  className?: string;
}) {
  return (
    <Alert variant={tone === "error" ? "destructive" : "default"} className={className}>
      {tone === "error" ? <TriangleAlert aria-hidden /> : <CircleAlert aria-hidden />}
      <AlertTitle>{problem.title}</AlertTitle>
      <AlertDescription className="flex flex-col gap-2 text-foreground">
        <p className="text-pretty">{problem.action}</p>
        {problem.button && (
          <Button size="sm" variant="outline" className="w-fit" onClick={problem.button.onClick}>
            {problem.button.label}
          </Button>
        )}
        {problem.detail && (
          <details className="text-xs text-muted-foreground">
            <summary className="cursor-pointer select-none">Details</summary>
            <code className="mt-1 block break-words">{problem.detail}</code>
          </details>
        )}
      </AlertDescription>
    </Alert>
  );
}
