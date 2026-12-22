import type { ReactNode } from "react";

/** A whole-page message: an error to fix or a first step to take. */
export function Message({ title, text, children }: { title: string; text: string; children?: ReactNode }) {
  return (
    <div className="page message">
      <h1>{title}</h1>
      <p>{text}</p>
      {children && <div className="buttons">{children}</div>}
    </div>
  );
}
