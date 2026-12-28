import type { ButtonHTMLAttributes, ReactNode } from 'react';

export function cx(...c: (string | false | null | undefined)[]): string {
  return c.filter(Boolean).join(' ');
}

/** Dark panel used by every overlay. */
export function Panel({ className, children, ...rest }: { className?: string; children: ReactNode; ref?: React.Ref<HTMLDivElement> } & React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cx(
        'rounded-2xl border border-white/10 bg-slate-950/95 shadow-[0_8px_28px_rgba(10,7,4,0.4)]',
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
          ? 'border-accent-300/50 bg-accent-300/15 text-accent-200'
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
    <kbd className="inline-grid min-w-6 place-items-center rounded-md border border-white/15 bg-white/5 px-1.5 py-0.5 font-mono text-xs text-slate-200">
      {children}
    </kbd>
  );
}

export function SectionLabel({ children }: { children: ReactNode }) {
  return <div className="text-xs font-semibold uppercase tracking-[0.14em] text-slate-300">{children}</div>;
}
