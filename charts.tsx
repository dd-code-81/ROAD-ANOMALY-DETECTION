import { CartesianGrid, Cell, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis, BarChart, Bar, AreaChart, Area } from "recharts";
import { areas, damageDistribution, severityCounts, weeklyTrend } from "./data";
import { Card, CardBody, SectionTitle } from "./shared";

const tick = { fill: "var(--color-muted-foreground)", fontSize: 10 };

export function DetectionTrendChart({ compact = false }: { compact?: boolean }) {
  return <Card><CardBody>
    <SectionTitle title="Detection activity" detail="Anomaly reports logged each day · this week" />
    <div className={compact ? "h-[215px]" : "h-[290px]"}><ResponsiveContainer width="100%" height="100%"><AreaChart data={weeklyTrend} margin={{ top: 8, right: 3, bottom: 0, left: -21 }}>
      <defs><linearGradient id="trendFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="var(--color-chart-1)" stopOpacity={0.17} /><stop offset="100%" stopColor="var(--color-chart-1)" stopOpacity={0} /></linearGradient></defs>
      <CartesianGrid vertical={false} stroke="var(--color-border)" strokeDasharray="4 5" />
      <XAxis dataKey="day" axisLine={false} tickLine={false} tick={tick} dy={9} />
      <YAxis axisLine={false} tickLine={false} tick={tick} />
      <Tooltip contentStyle={{ background: "var(--color-popover)", borderColor: "var(--color-border)", borderRadius: 12, fontSize: 11, color: "var(--color-foreground)" }} />
      <Area type="monotone" dataKey="total" stroke="var(--color-chart-1)" strokeWidth={2.5} fill="url(#trendFill)" />
      <Area type="monotone" dataKey="critical" stroke="var(--color-chart-4)" strokeWidth={2} fill="transparent" strokeDasharray="4 4" />
    </AreaChart></ResponsiveContainer></div>
    <div className="mt-3 flex items-center gap-4 text-[10px] text-muted-foreground"><span className="inline-flex items-center gap-1.5"><span className="size-2 rounded-full bg-chart-1" />All detections</span><span className="inline-flex items-center gap-1.5"><span className="size-2 rounded-full bg-chart-4" />Critical cases</span></div>
  </CardBody></Card>;
}

export function DamageDonutChart() {
  return <Card><CardBody>
    <SectionTitle title="Damage classification" detail="1,058 anomalies · all inspection sources" />
    <div className="flex flex-col items-center gap-4 sm:flex-row sm:justify-between">
      <div className="relative h-[170px] w-full max-w-[190px]"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={damageDistribution} dataKey="value" innerRadius={51} outerRadius={76} paddingAngle={3} stroke="none">{damageDistribution.map((item) => <Cell key={item.name} fill={item.fill} />)}</Pie><Tooltip contentStyle={{ background: "var(--color-popover)", borderColor: "var(--color-border)", borderRadius: 12, fontSize: 11, color: "var(--color-foreground)" }} /></PieChart></ResponsiveContainer><div className="pointer-events-none absolute inset-0 grid place-items-center text-center"><div><div className="text-[22px] font-semibold tracking-tight text-foreground">1,058</div><div className="text-[9px] text-muted-foreground">total</div></div></div></div>
      <div className="w-full flex-1 space-y-3">{damageDistribution.map((item) => <div key={item.name} className="flex items-center justify-between gap-2 text-[11px]"><div className="flex min-w-0 items-center gap-2"><span className="size-2 shrink-0 rounded-full" style={{ backgroundColor: item.fill }} /><span className="truncate text-muted-foreground">{item.name}</span></div><span className="font-semibold tabular-nums text-foreground">{item.value}</span></div>)}</div>
    </div>
  </CardBody></Card>;
}

export function SeverityBars() {
  const total = severityCounts.reduce((sum, item) => sum + item.count, 0);
  return <Card><CardBody><SectionTitle title="Severity profile" detail="Current distribution by assessed level" />
    <div className="mt-5 space-y-4">{severityCounts.map((item) => <div key={item.label}>
      <div className="mb-1.5 flex items-center justify-between text-[11px]"><span className="font-medium text-foreground">{item.label}</span><span className="tabular-nums text-muted-foreground">{item.count} <span className="ml-1 text-[10px]">({Math.round(item.count / total * 100)}%)</span></span></div>
      <div className="h-1.5 overflow-hidden rounded-full bg-muted"><div className={`h-full rounded-full ${item.color}`} style={{ width: `${item.count / total * 100}%` }} /></div>
    </div>)}</div>
  </CardBody></Card>;
}

export function AreaBarChart() {
  const chartData = areas.map((area) => ({ name: area.name.replace(" District", "").replace(" Ward", ""), detections: area.detections }));
  return <Card><CardBody><SectionTitle title="Geographic distribution" detail="Reported anomalies by service area" />
    <div className="h-[220px]"><ResponsiveContainer width="100%" height="100%"><BarChart data={chartData} margin={{ top: 4, right: 0, bottom: 0, left: -24 }}><CartesianGrid vertical={false} stroke="var(--color-border)" strokeDasharray="4 5" /><XAxis dataKey="name" axisLine={false} tickLine={false} tick={tick} dy={8} /><YAxis axisLine={false} tickLine={false} tick={tick} /><Tooltip contentStyle={{ background: "var(--color-popover)", borderColor: "var(--color-border)", borderRadius: 12, fontSize: 11, color: "var(--color-foreground)" }} /><Bar dataKey="detections" fill="var(--color-chart-1)" radius={[5, 5, 0, 0]} maxBarSize={33} /></BarChart></ResponsiveContainer></div>
  </CardBody></Card>;
}

export function ConditionLineChart() {
  const data = [{ month: "Jan", score: 78 }, { month: "Feb", score: 76 }, { month: "Mar", score: 74 }, { month: "Apr", score: 72 }, { month: "May", score: 70 }, { month: "Jun", score: 73 }, { month: "Jul", score: 71 }, { month: "Aug", score: 74 }, { month: "Sep", score: 76 }, { month: "Oct", score: 77 }, { month: "Nov", score: 79 }, { month: "Dec", score: 81 }];
  return <Card><CardBody><SectionTitle title="Network condition over time" detail="Average surface condition score · higher is better" />
    <div className="h-[300px]"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 10, right: 8, bottom: 0, left: -18 }}><CartesianGrid vertical={false} stroke="var(--color-border)" strokeDasharray="4 5" /><XAxis dataKey="month" axisLine={false} tickLine={false} tick={tick} dy={9} /><YAxis domain={[40, 100]} axisLine={false} tickLine={false} tick={tick} /><Tooltip contentStyle={{ background: "var(--color-popover)", borderColor: "var(--color-border)", borderRadius: 12, fontSize: 11, color: "var(--color-foreground)" }} /><Line type="monotone" dataKey="score" stroke="var(--color-chart-1)" strokeWidth={3} dot={{ r: 3, fill: "var(--color-chart-1)", strokeWidth: 0 }} activeDot={{ r: 5 }} /></LineChart></ResponsiveContainer></div>
    </CardBody></Card>;
}

export function ConditionAreaChart() {
  const data = [{ day: "W1", new: 148, repaired: 116 }, { day: "W2", new: 172, repaired: 143 }, { day: "W3", new: 139, repaired: 155 }, { day: "W4", new: 191, repaired: 162 }, { day: "W5", new: 158, repaired: 174 }, { day: "W6", new: 182, repaired: 188 }];
  return <Card><CardBody><SectionTitle title="Damage and resolution" detail="Weekly cases opened vs. completed" /><div className="h-[245px]"><ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 5, right: 0, bottom: 0, left: -20 }}><CartesianGrid vertical={false} stroke="var(--color-border)" strokeDasharray="4 5" /><XAxis dataKey="day" axisLine={false} tickLine={false} tick={tick} /><YAxis axisLine={false} tickLine={false} tick={tick} /><Tooltip contentStyle={{ background: "var(--color-popover)", borderColor: "var(--color-border)", borderRadius: 12, fontSize: 11, color: "var(--color-foreground)" }} /><Line type="monotone" dataKey="new" name="New damage" stroke="var(--color-chart-4)" strokeWidth={2.5} /><Line type="monotone" dataKey="repaired" name="Repaired" stroke="var(--color-chart-2)" strokeWidth={2.5} /></LineChart></ResponsiveContainer></div></CardBody></Card>;
}