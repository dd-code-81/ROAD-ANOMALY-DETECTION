import type { ReactNode } from "react";
import { ArrowDownRight, ArrowUpRight, ChevronRight, CircleHelp } from "lucide-react";
import { Link } from "@tanstack/react-router";

export function PageHeading({ eyebrow, title, description, actions }: { eyebrow?: string; title: string; description?: string; actions?: ReactNode }) {
  return <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
    <div className="min-w-0">
      {eyebrow && <div className="mb-2 text-[11px] font-semibold uppercase tracking-[0.15em] text-brand-blue">{eyebrow}</div>}
      <h1 className="text-[26px] font-semibold tracking-[-0.035em] text-foreground sm:text-[30px]">{title}</h1>
      {description && <p className="mt-1.5 max-w-3xl text-sm text-muted-foreground">{description}</p>}
    </div>
    {actions && <div className="flex shrink-0 flex-wrap items-center gap-2">{actions}</div>}
  </div>;
}

export function SectionTitle({ title, detail, action }: { title: string; detail?: string; action?: ReactNode }) {
  return <div className="mb-4 flex items-center justify-between gap-3">
    <div className="min-w-0"><h2 className="truncate text-[15px] font-semibold tracking-tight text-foreground">{title}</h2>{detail && <p className="mt-1 text-xs text-muted-foreground">{detail}</p>}</div>
    {action}
  </div>;
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`surface-card min-w-0 ${className}`}>{children}</section>;
}

export function CardBody({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`p-5 ${className}`}>{children}</div>;
}

export function Metric({ label, value, change, icon: Icon, tone = "blue", footer }: { label: string; value: string; change?: string; icon: typeof CircleHelp; tone?: "blue" | "red" | "green" | "amber"; footer?: ReactNode }) {
  const tones = { blue: "bg-brand-blue/10 text-brand-blue", red: "bg-brand-critical/10 text-brand-critical", green: "bg-brand-success/10 text-brand-success", amber: "bg-brand-warning/15 text-amber-700 dark:text-brand-warning" };
  const positive = change?.startsWith("+");
  return <Card className="overflow-hidden"><div className="p-4 sm:p-5">
    <div className="flex items-start justify-between gap-3"><p className="text-[12px] font-medium text-muted-foreground">{label}</p><span className={`grid size-9 shrink-0 place-items-center rounded-xl ${tones[tone]}`}><Icon size={17} strokeWidth={1.8} /></span></div>
    <div className="mt-3 flex items-end justify-between gap-2"><div className="text-[28px] font-semibold leading-none tracking-[-0.04em] tabular-nums text-foreground">{value}</div>{change && <span className={`mb-0.5 inline-flex items-center gap-0.5 text-[11px] font-semibold ${positive ? "text-brand-success" : "text-brand-critical"}`}>{positive ? <ArrowUpRight size={13} /> : <ArrowDownRight size={13} />}{change.replace(/[+−-]/, "")}</span>}</div>
    {footer && <div className="mt-3">{footer}</div>}
    {!footer && <div className="mt-2 text-[11px] text-muted-foreground">vs. previous 30 days</div>}
  </div></Card>;
}

export function DemoFlag({ className = "" }: { className?: string }) {
  return <span className={`inline-flex items-center gap-1.5 rounded-full border border-brand-warning/25 bg-brand-warning/10 px-2.5 py-1 text-[10px] font-semibold uppercase tracking-[0.08em] text-amber-800 dark:text-brand-warning ${className}`}><span className="size-1.5 rounded-full bg-brand-warning" />Demonstration data</span>;
}

export function Pill({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <span className={`inline-flex items-center whitespace-nowrap rounded-full px-2.5 py-1 text-[11px] font-medium ${className}`}>{children}</span>;
}

export function Button({ children, variant = "primary", className = "", ...props }: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "ghost" | "danger" }) {
  const variants = {
    primary: "bg-primary text-primary-foreground shadow-sm hover:bg-primary/90",
    secondary: "border border-border bg-card text-foreground hover:bg-accent",
    ghost: "text-muted-foreground hover:bg-accent hover:text-foreground",
    danger: "bg-brand-critical text-white hover:bg-brand-critical/90",
  };
  return <button className={`inline-flex min-h-9 items-center justify-center gap-2 rounded-lg px-3.5 text-[12px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${variants[variant]} ${className}`} {...props}>{children}</button>;
}

export function TextLink({ to, children }: { to: string; children: ReactNode }) {
  return <Link to={to as "/"} className="inline-flex items-center gap-1 text-xs font-semibold text-brand-blue hover:underline">{children}<ChevronRight size={14} /></Link>;
}

export function EmptyState({ title, message }: { title: string; message: string }) {
  return <div className="grid min-h-48 place-items-center px-6 text-center"><div><div className="mx-auto mb-3 grid size-11 place-items-center rounded-2xl bg-muted text-muted-foreground"><CircleHelp size={20} /></div><h3 className="text-sm font-semibold text-foreground">{title}</h3><p className="mt-1 max-w-sm text-xs leading-5 text-muted-foreground">{message}</p></div></div>;
}