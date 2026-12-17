export type Severity = "Minor" | "Moderate" | "Severe" | "Critical";
export type RepairStatus = "Pending" | "Under Review" | "Approved" | "In Progress" | "Completed";

export interface Detection {
  id: string;
  type: string;
  severity: Severity;
  confidence: number;
  location: string;
  area: string;
  time: string;
  source: string;
  status: RepairStatus;
  latitude: number;
  longitude: number;
}

export const detections: Detection[] = [
  { id: "RD-2841", type: "Pothole", severity: "Critical", confidence: 98.2, location: "Market Street", area: "Central Ward", time: "18 min ago", source: "Vehicle patrol", status: "Pending", latitude: 37.7749, longitude: -122.4194 },
  { id: "RD-2839", type: "Alligator crack", severity: "Severe", confidence: 94.7, location: "Oak Avenue", area: "North District", time: "52 min ago", source: "Field inspection", status: "Under Review", latitude: 37.7843, longitude: -122.4091 },
  { id: "RD-2836", type: "Longitudinal crack", severity: "Moderate", confidence: 91.3, location: "Civic Boulevard", area: "East Ward", time: "2 hr ago", source: "Vehicle patrol", status: "Approved", latitude: 37.7684, longitude: -122.4025 },
  { id: "RD-2832", type: "Pothole", severity: "Severe", confidence: 96.8, location: "Harbor Road", area: "South District", time: "5 hr ago", source: "Public report", status: "In Progress", latitude: 37.7592, longitude: -122.4148 },
  { id: "RD-2827", type: "Transverse crack", severity: "Minor", confidence: 89.1, location: "Pine Street", area: "Central Ward", time: "Yesterday", source: "Field inspection", status: "Completed", latitude: 37.7791, longitude: -122.426 },
  { id: "RD-2824", type: "Pothole", severity: "Critical", confidence: 97.6, location: "Mission Road", area: "West District", time: "Yesterday", source: "Vehicle patrol", status: "Pending", latitude: 37.7625, longitude: -122.4312 },
  { id: "RD-2818", type: "Alligator crack", severity: "Moderate", confidence: 92.3, location: "Grand Avenue", area: "North District", time: "2 days ago", source: "Field inspection", status: "Under Review", latitude: 37.791, longitude: -122.418 },
  { id: "RD-2812", type: "Longitudinal crack", severity: "Severe", confidence: 95.5, location: "River Parkway", area: "East Ward", time: "3 days ago", source: "Vehicle patrol", status: "Pending", latitude: 37.7701, longitude: -122.391 },
];

export const damageDistribution = [
  { name: "Potholes", value: 382, fill: "var(--color-chart-1)" },
  { name: "Longitudinal", value: 294, fill: "var(--color-chart-2)" },
  { name: "Alligator", value: 218, fill: "var(--color-chart-3)" },
  { name: "Transverse", value: 164, fill: "var(--color-chart-5)" },
];

export const weeklyTrend = [
  { day: "Mon", total: 82, critical: 9 },
  { day: "Tue", total: 108, critical: 12 },
  { day: "Wed", total: 96, critical: 7 },
  { day: "Thu", total: 142, critical: 16 },
  { day: "Fri", total: 119, critical: 11 },
  { day: "Sat", total: 74, critical: 5 },
  { day: "Sun", total: 91, critical: 8 },
];

export const severityCounts = [
  { label: "Minor", count: 318, color: "bg-brand-success" },
  { label: "Moderate", count: 424, color: "bg-brand-warning" },
  { label: "Severe", count: 246, color: "bg-orange-500" },
  { label: "Critical", count: 70, color: "bg-brand-critical" },
];

export const repairs = [
  { id: "WRK-091", detection: "RD-2841", road: "Market Street · Central Ward", priority: "Critical", status: "Pending" as RepairStatus, assigned: "Unassigned", due: "Today" },
  { id: "WRK-089", detection: "RD-2839", road: "Oak Avenue · North District", priority: "High", status: "Under Review" as RepairStatus, assigned: "M. Chen", due: "In 3 days" },
  { id: "WRK-087", detection: "RD-2832", road: "Harbor Road · South District", priority: "High", status: "In Progress" as RepairStatus, assigned: "J. Rivera", due: "In 2 days" },
  { id: "WRK-082", detection: "RD-2827", road: "Pine Street · Central Ward", priority: "Low", status: "Completed" as RepairStatus, assigned: "A. Brooks", due: "Completed" },
];

export const notifications = [
  { id: "NTF-001", category: "Critical damage", title: "Critical pothole detected", message: "RD-2841 on Market Street needs urgent review.", time: "18 min ago", unread: true },
  { id: "NTF-002", category: "Inspection uploaded", title: "New inspection received", message: "Vehicle patrol uploaded a road survey for Central Ward.", time: "44 min ago", unread: true },
  { id: "NTF-003", category: "Repair update", title: "Repair work started", message: "WRK-087 is now in progress on Harbor Road.", time: "5 hr ago", unread: false },
  { id: "NTF-004", category: "Analysis complete", title: "Road condition report ready", message: "The weekly North District summary is available.", time: "Yesterday", unread: false },
];

export const areas = [
  { name: "Central Ward", detections: 286, score: 61, change: "+8.2%" },
  { name: "North District", detections: 241, score: 68, change: "+3.1%" },
  { name: "East Ward", detections: 198, score: 74, change: "−2.4%" },
  { name: "South District", detections: 176, score: 57, change: "+5.7%" },
];

export function severityClass(severity: Severity | string) {
  return ({
    Minor: "bg-brand-success/10 text-brand-success",
    Moderate: "bg-brand-warning/15 text-amber-700 dark:text-brand-warning",
    Severe: "bg-orange-500/10 text-orange-600 dark:text-orange-300",
    Critical: "bg-brand-critical/10 text-brand-critical",
  } as Record<string, string>)[severity] ?? "bg-muted text-muted-foreground";
}

export function statusClass(status: RepairStatus | string) {
  return ({
    Pending: "bg-muted text-muted-foreground",
    "Under Review": "bg-brand-warning/15 text-amber-700 dark:text-brand-warning",
    Approved: "bg-brand-blue/10 text-brand-blue",
    "In Progress": "bg-brand-blue/10 text-brand-blue",
    Completed: "bg-brand-success/10 text-brand-success",
  } as Record<string, string>)[status] ?? "bg-muted text-muted-foreground";
}

export function downloadCsv(filename: string, rows: Array<Record<string, string | number>>) {
  if (!rows.length) return;
  const keys = Object.keys(rows[0] ?? {});
  const escape = (value: string | number) => `"${String(value).replaceAll('"', '""')}"`;
  const csv = [keys.map(escape).join(","), ...rows.map((row) => keys.map((key) => escape(row[key] ?? "")).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}