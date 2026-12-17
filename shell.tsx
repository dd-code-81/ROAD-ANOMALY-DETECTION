import { useEffect, useState, type FormEvent, type ReactNode } from "react";
import { Bell, ChevronDown, Command, LayoutDashboard, Map, Menu, Moon, Radar, Search, Settings, ShieldCheck, Siren, Sun, Users, Wrench, X, Activity, ClipboardList, LineChart, ScanLine, MapPinned, Radio, CircleHelp } from "lucide-react";
import { Link, useLocation, useNavigate } from "@tanstack/react-router";
import { toast } from "sonner";
import { notifications } from "./data";

const primaryNavigation = [
  { section: "Overview", items: [{ label: "Executive dashboard", path: "/", icon: LayoutDashboard }] },
  { section: "Intelligence", items: [
    { label: "Detection studio", path: "/studio", icon: ScanLine },
    { label: "Live monitoring", path: "/monitoring", icon: Radio },
    { label: "Geospatial map", path: "/map", icon: Map },
    { label: "Detection records", path: "/detections", icon: ClipboardList },
    { label: "Road condition", path: "/condition", icon: LineChart },
  ] },
  { section: "Operations", items: [
    { label: "Repair priorities", path: "/repairs", icon: Wrench, badge: "8" },
    { label: "Reports & analytics", path: "/reports", icon: Activity },
    { label: "Notifications", path: "/notifications", icon: Bell, badge: String(notifications.filter((item) => item.unread).length) },
  ] },
  { section: "Administration", items: [
    { label: "User management", path: "/users", icon: Users },
    { label: "Settings", path: "/settings", icon: Settings },
  ] },
] as const;

export function AppShell({ title, children }: { title: string; children: ReactNode }) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [darkMode, setDarkMode] = useState(false);
  const [search, setSearch] = useState("");
  const location = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    const saved = window.localStorage.getItem("roadwise-theme") === "dark";
    setDarkMode(saved);
    document.documentElement.classList.toggle("dark", saved);
  }, []);

  function toggleTheme() {
    const next = !darkMode;
    setDarkMode(next);
    document.documentElement.classList.toggle("dark", next);
    window.localStorage.setItem("roadwise-theme", next ? "dark" : "light");
  }

  function submitSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void navigate({ to: "/detections", search: { q: search || undefined } });
    setSidebarOpen(false);
  }

  const sidebar = <aside className="flex h-full w-[252px] shrink-0 flex-col bg-sidebar text-sidebar-foreground">
    <div className="flex h-[72px] items-center gap-3 border-b border-sidebar-border px-5">
      <div className="grid size-9 place-items-center rounded-xl bg-sidebar-primary text-sidebar-primary-foreground"><Radar size={20} strokeWidth={2.2} /></div>
      <div className="min-w-0"><div className="text-[15px] font-semibold tracking-[-0.025em]">Roadwise<span className="text-sidebar-primary"> AI</span></div><div className="mt-0.5 text-[9px] font-medium uppercase tracking-[0.17em] text-sidebar-foreground/50">Infrastructure intelligence</div></div>
      <button onClick={() => setSidebarOpen(false)} className="ml-auto grid size-8 place-items-center rounded-lg text-sidebar-foreground/60 hover:bg-sidebar-accent md:hidden" aria-label="Close navigation"><X size={17} /></button>
    </div>

    <div className="border-b border-sidebar-border px-4 py-4">
      <div className="flex items-center gap-3 rounded-xl border border-sidebar-border bg-sidebar-accent/70 px-3 py-2.5">
        <div className="grid size-8 place-items-center rounded-lg bg-sidebar-primary/15 text-sidebar-primary"><MapPinned size={16} /></div>
        <div className="min-w-0 flex-1"><div className="truncate text-xs font-semibold">City of San Francisco</div><div className="mt-0.5 text-[10px] text-sidebar-foreground/55">Municipal workspace</div></div><ChevronDown size={14} className="text-sidebar-foreground/45" />
      </div>
    </div>

    <nav aria-label="Main navigation" className="nav-scrollbar flex-1 overflow-y-auto px-3 py-4">
      {primaryNavigation.map((group) => <div key={group.section} className="mb-5">
        <div className="mb-2 px-3 text-[9px] font-semibold uppercase tracking-[0.17em] text-sidebar-foreground/40">{group.section}</div>
        <div className="space-y-0.5">{group.items.map((item) => {
          const Icon = item.icon;
          const active = location.pathname === item.path || (item.path !== "/" && location.pathname.startsWith(item.path));
          return <Link key={item.path} to={item.path} onClick={() => setSidebarOpen(false)} className={`group flex min-h-9 items-center gap-3 rounded-lg px-3 text-[12px] transition-colors ${active ? "bg-sidebar-accent text-sidebar-accent-foreground shadow-sm" : "text-sidebar-foreground/70 hover:bg-sidebar-accent/75 hover:text-sidebar-foreground"}`}>
            <Icon size={16} strokeWidth={active ? 2.2 : 1.8} className={active ? "text-sidebar-primary" : "text-sidebar-foreground/55 group-hover:text-sidebar-foreground"} />
            <span className="min-w-0 flex-1 truncate font-medium">{item.label}</span>
            {"badge" in item && item.badge && <span className={`rounded-md px-1.5 py-0.5 text-[9px] font-semibold ${active ? "bg-sidebar-primary/15 text-sidebar-primary" : "bg-sidebar-accent text-sidebar-foreground/55"}`}>{item.badge}</span>}
          </Link>;
        })}</div>
      </div>)}
    </nav>

    <div className="border-t border-sidebar-border p-3">
      <Link to="/welcome" className="mb-3 flex items-center gap-3 rounded-lg px-3 py-2 text-[11px] text-sidebar-foreground/70 hover:bg-sidebar-accent hover:text-sidebar-foreground"><CircleHelp size={15} />Platform overview<ChevronDown size={13} className="ml-auto -rotate-90" /></Link>
      <div className="flex items-center gap-2.5 rounded-xl border border-sidebar-border bg-sidebar-accent/70 px-3 py-2.5">
        <div className="grid size-8 shrink-0 place-items-center rounded-full bg-sidebar-primary/20 text-[11px] font-bold text-sidebar-primary">MC</div>
        <div className="min-w-0 flex-1"><div className="truncate text-[11px] font-semibold">Municipal Control</div><div className="mt-0.5 truncate text-[9px] text-sidebar-foreground/50">Administrator · demo</div></div><ChevronDown size={14} className="text-sidebar-foreground/45" />
      </div>
    </div>
  </aside>;

  return <div className="min-h-screen bg-background text-foreground">
    {sidebarOpen && <button className="fixed inset-0 z-40 bg-brand-navy/45 md:hidden" aria-label="Close navigation overlay" onClick={() => setSidebarOpen(false)} />}
    <div className="flex min-h-screen">
      <div className={`fixed inset-y-0 left-0 z-50 transition-transform duration-200 md:sticky md:top-0 md:translate-x-0 ${sidebarOpen ? "translate-x-0" : "-translate-x-full"}`}>{sidebar}</div>
      <main className="min-w-0 flex-1">
        <header className="sticky top-0 z-30 flex h-[68px] items-center gap-3 border-b border-border/80 bg-card/90 px-4 backdrop-blur-xl sm:px-6 lg:px-8">
          <button onClick={() => setSidebarOpen(true)} className="grid size-9 shrink-0 place-items-center rounded-lg text-muted-foreground hover:bg-muted md:hidden" aria-label="Open navigation"><Menu size={18} /></button>
          <div className="hidden min-w-0 items-center gap-2 text-xs text-muted-foreground sm:flex"><span>Operations</span><span className="text-border">/</span><span className="truncate font-medium text-foreground">{title}</span></div>
          <form onSubmit={submitSearch} role="search" className="relative ml-auto hidden w-full max-w-[330px] md:block">
            <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
            <input aria-label="Search detections" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search roads, detections..." className="h-9 w-full rounded-lg border border-border bg-background pl-9 pr-10 text-[11px] outline-hidden transition focus:border-brand-blue focus:ring-3 focus:ring-brand-blue/15" />
            <span className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded border border-border bg-card px-1.5 py-0.5 text-[9px] text-muted-foreground"><Command size={10} /></span>
          </form>
          <div className="ml-auto flex shrink-0 items-center gap-1 md:ml-0">
            <button onClick={toggleTheme} className="grid size-9 place-items-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground" aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}>{darkMode ? <Sun size={17} /> : <Moon size={17} />}</button>
            <Link to="/notifications" className="relative grid size-9 place-items-center rounded-lg text-muted-foreground hover:bg-muted hover:text-foreground" aria-label="Notifications"><Bell size={17} /><span className="absolute right-1.5 top-1.5 size-2 rounded-full border-2 border-card bg-brand-critical" /></Link>
            <div className="ml-1 hidden h-7 w-px bg-border sm:block" />
            <button onClick={() => toast.info("This preview uses a demonstration workspace identity.")} className="ml-1 flex items-center gap-2 rounded-lg py-1 pl-1 pr-1.5 hover:bg-muted" aria-label="User menu"><div className="grid size-8 place-items-center rounded-full bg-brand-blue/10 text-[10px] font-bold text-brand-blue">MC</div><span className="hidden text-left sm:block"><span className="block text-[10px] font-semibold leading-4">M. Carter</span><span className="block text-[9px] leading-3 text-muted-foreground">City administrator</span></span><ChevronDown size={13} className="hidden text-muted-foreground sm:block" /></button>
          </div>
        </header>
        <div className="mx-auto w-full max-w-[1580px] px-4 py-6 sm:px-6 lg:px-8 lg:py-7">
          {children}
          <footer className="mt-10 flex flex-wrap items-center justify-between gap-2 border-t border-border/70 pt-4 text-[10px] text-muted-foreground"><span>Roadwise AI · Municipal infrastructure intelligence</span><span className="inline-flex items-center gap-1.5"><ShieldCheck size={12} />Demo environment · operational data is illustrative</span></footer>
        </div>
      </main>
    </div>
  </div>;
}