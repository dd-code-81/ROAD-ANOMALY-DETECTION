CREATE TABLE public.detections (
  id text PRIMARY KEY,
  damage_type text NOT NULL,
  severity text NOT NULL,
  confidence numeric(5,4) NOT NULL,
  location text NOT NULL,
  latitude double precision,
  longitude double precision,
  detected_at timestamptz NOT NULL,
  inspection_source text NOT NULL,
  repair_status text NOT NULL DEFAULT 'Pending',
  image_url text,
  is_demo boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT detections_severity_value CHECK (severity IN ('Minor', 'Moderate', 'Severe', 'Critical')),
  CONSTRAINT detections_status_value CHECK (repair_status IN ('Pending', 'Under Review', 'Approved', 'In Progress', 'Completed')),
  CONSTRAINT detections_confidence_range CHECK (confidence >= 0 AND confidence <= 1)
);

CREATE INDEX detections_detected_at_idx ON public.detections (detected_at DESC, id);
CREATE INDEX detections_severity_idx ON public.detections (severity, detected_at DESC);
CREATE INDEX detections_location_idx ON public.detections (location);
ALTER TABLE public.detections ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Signed-in users can read road detections" ON public.detections FOR SELECT TO authenticated USING (true);

CREATE TABLE public.road_segments (
  id text PRIMARY KEY,
  name text NOT NULL,
  area text NOT NULL,
  condition_score integer NOT NULL,
  inspected_at timestamptz NOT NULL,
  is_demo boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT road_segments_condition_score_range CHECK (condition_score BETWEEN 0 AND 100)
);
CREATE INDEX road_segments_area_idx ON public.road_segments (area, name);
ALTER TABLE public.road_segments ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Signed-in users can read road segments" ON public.road_segments FOR SELECT TO authenticated USING (true);

CREATE TABLE public.repairs (
  id text PRIMARY KEY,
  detection_id text REFERENCES public.detections(id) ON DELETE SET NULL,
  road_name text NOT NULL,
  priority text NOT NULL,
  status text NOT NULL DEFAULT 'Pending',
  assigned_to text,
  target_date date,
  engineer_remarks text,
  is_demo boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT repairs_priority_value CHECK (priority IN ('Critical', 'High', 'Medium', 'Low')),
  CONSTRAINT repairs_status_value CHECK (status IN ('Pending', 'Under Review', 'Approved', 'In Progress', 'Completed'))
);
CREATE INDEX repairs_status_idx ON public.repairs (status, priority, created_at DESC);
CREATE INDEX repairs_detection_id_idx ON public.repairs (detection_id);
ALTER TABLE public.repairs ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Signed-in users can read repair records" ON public.repairs FOR SELECT TO authenticated USING (true);

CREATE TABLE public.notifications (
  id text PRIMARY KEY,
  category text NOT NULL,
  title text NOT NULL,
  message text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  read_at timestamptz,
  is_demo boolean NOT NULL DEFAULT false
);
CREATE INDEX notifications_created_at_idx ON public.notifications (created_at DESC, id);
ALTER TABLE public.notifications ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Signed-in users can read notifications" ON public.notifications FOR SELECT TO authenticated USING (true);

INSERT INTO public.detections (id, damage_type, severity, confidence, location, latitude, longitude, detected_at, inspection_source, repair_status, is_demo) VALUES
('RD-2841', 'Pothole', 'Critical', 0.9820, 'Market Street, Central Ward', 37.7749, -122.4194, now() - interval '18 minutes', 'Vehicle patrol', 'Pending', true),
('RD-2839', 'Alligator crack', 'Severe', 0.9470, 'Oak Avenue, North District', 37.7843, -122.4091, now() - interval '52 minutes', 'Field inspection', 'Under Review', true),
('RD-2836', 'Longitudinal crack', 'Moderate', 0.9130, 'Civic Boulevard, East Ward', 37.7684, -122.4025, now() - interval '2 hours', 'Vehicle patrol', 'Approved', true),
('RD-2832', 'Pothole', 'Severe', 0.9680, 'Harbor Road, South District', 37.7592, -122.4148, now() - interval '5 hours', 'Public report', 'In Progress', true),
('RD-2827', 'Transverse crack', 'Minor', 0.8910, 'Pine Street, Central Ward', 37.7791, -122.4260, now() - interval '1 day', 'Field inspection', 'Completed', true),
('RD-2824', 'Pothole', 'Critical', 0.9760, 'Mission Road, West District', 37.7625, -122.4312, now() - interval '1 day 3 hours', 'Vehicle patrol', 'Pending', true),
('RD-2818', 'Alligator crack', 'Moderate', 0.9230, 'Grand Avenue, North District', 37.7910, -122.4180, now() - interval '2 days', 'Field inspection', 'Under Review', true),
('RD-2812', 'Longitudinal crack', 'Severe', 0.9550, 'River Parkway, East Ward', 37.7701, -122.3910, now() - interval '3 days', 'Vehicle patrol', 'Pending', true);

INSERT INTO public.road_segments (id, name, area, condition_score, inspected_at, is_demo) VALUES
('SEG-01', 'Market Street', 'Central Ward', 42, now() - interval '18 minutes', true),
('SEG-02', 'Oak Avenue', 'North District', 58, now() - interval '52 minutes', true),
('SEG-03', 'Civic Boulevard', 'East Ward', 73, now() - interval '2 hours', true),
('SEG-04', 'Harbor Road', 'South District', 49, now() - interval '5 hours', true),
('SEG-05', 'Pine Street', 'Central Ward', 86, now() - interval '1 day', true),
('SEG-06', 'Mission Road', 'West District', 38, now() - interval '1 day 3 hours', true);

INSERT INTO public.repairs (id, detection_id, road_name, priority, status, assigned_to, target_date, engineer_remarks, is_demo) VALUES
('WRK-091', 'RD-2841', 'Market Street · Central Ward', 'Critical', 'Pending', 'Unassigned', current_date + 1, 'Lane hazard requires urgent site verification.', true),
('WRK-089', 'RD-2839', 'Oak Avenue · North District', 'High', 'Under Review', 'M. Chen', current_date + 3, 'Assess affected lane width before dispatch.', true),
('WRK-087', 'RD-2832', 'Harbor Road · South District', 'High', 'In Progress', 'J. Rivera', current_date + 2, 'Temporary patch in progress.', true),
('WRK-082', 'RD-2827', 'Pine Street · Central Ward', 'Low', 'Completed', 'A. Brooks', current_date - 2, 'Surface sealed; follow-up inspection complete.', true);

INSERT INTO public.notifications (id, category, title, message, created_at, is_demo) VALUES
('NTF-001', 'Critical damage', 'Critical pothole detected', 'RD-2841 on Market Street needs urgent review.', now() - interval '18 minutes', true),
('NTF-002', 'Inspection uploaded', 'New inspection received', 'Vehicle patrol uploaded a new road survey for Central Ward.', now() - interval '44 minutes', true),
('NTF-003', 'Repair update', 'Repair work started', 'WRK-087 is now in progress on Harbor Road.', now() - interval '5 hours', true),
('NTF-004', 'Analysis complete', 'Road condition report ready', 'The weekly North District summary is available.', now() - interval '1 day', true);