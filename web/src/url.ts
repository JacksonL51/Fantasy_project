import { useCallback } from "react";
import { useSearchParams } from "react-router";

/** Page settings kept in the address. Setting a value to "" removes it. */
export function useUrl() {
  const [params, setParams] = useSearchParams();
  const set = useCallback(
    (changes: Record<string, string>, replace = false) =>
      setParams(
        (current) => {
          const next = new URLSearchParams(current);
          for (const [name, value] of Object.entries(changes)) {
            if (value) next.set(name, value);
            else next.delete(name);
          }
          return next;
        },
        { replace, preventScrollReset: true },
      ),
    [setParams],
  );
  return [params, set] as const;
}

/** "3,5,3,x" as [3, 5]: whole numbers, each once. */
export const idsFromParam = (param: string | null): number[] => [
  ...new Set((param ?? "").split(",").filter((part) => /^\d+$/.test(part)).map(Number)),
];
