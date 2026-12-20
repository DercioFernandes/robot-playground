import type { ButtonHTMLAttributes, ReactNode } from 'react';

export function cx(...c: (string | false | null | undefined)[]): string {
  return c.filter(Boolean).join(' ');
}

/** Frosted dark panel used by every overlay. */
export function Panel({ className, children, ...rest }: { className?: string; children: ReactNode; ref?: React.Ref<HTMLDivElement> } & React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cx(
        'rounded-2xl border border-white/10 bg-slate-950/85 shadow-[0_8px_32px_rgba(0,0,0,0.45)] backdrop-blur-md',
        className,
      )}
      {...rest}
    >
      {children}
    </div>
  );
}

export function IconButton({
  label,
  active,
  className,
  children,
  ...rest
}: { label: string; active?: boolean; children: ReactNode } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      aria-pressed={active}
      className={cx(
        'grid h-10 w-10 place-items-center rounded-xl border transition-colors',
        active
          ? 'border-teal-300/50 bg-teal-300/15 text-teal-200'
          : 'border-white/10 bg-white/5 text-slate-300 hover:bg-white/10 hover:text-white',
        'disabled:cursor-not-allowed disabled:opacity-40',
        className,
      )}
      {...rest}
    >
      {children}
    </button>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="inline-grid min-w-6 place-items-center rounded-md border border-white/15 bg-white/5 px-1.5 py-0.5 font-mono text-[11px] text-slate-200">
      {children}
    </kbd>
  );
}

export function SectionLabel({ children }: { children: ReactNode }) {
  return <div className="text-[11px] font-semibold uppercase tracking-[0.14em] text-slate-300">{children}</div>;
}
