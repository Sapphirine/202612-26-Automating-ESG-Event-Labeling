-- The database of the daily report: the one thing the pipeline and the API share. The pipeline creates and fills it (esgnews-daily init-db); the API only reads it.
-- Dates: report_date is a calendar date in America/New_York (YYYY-MM-DD); published_at is UTC (ISO 8601 with Z).

CREATE TABLE IF NOT EXISTS issues (  -- the 35 MSCI ESG key issues; the pipeline checks that its prompt has exactly these names
    id     TEXT PRIMARY KEY,
    name   TEXT NOT NULL UNIQUE,
    pillar TEXT NOT NULL CHECK (pillar IN ('E', 'S', 'G'))
);

CREATE TABLE IF NOT EXISTS reports (  -- one row per day the pipeline has run, also when no article is left; the pipeline runs every hour and the report of today grows
    report_date   TEXT PRIMARY KEY,
    fetched       INTEGER NOT NULL,  -- distinct articles processed for the day so far (count of `processed`)
    passed        INTEGER NOT NULL,  -- of those, the ones the prefilter let through
    article_count INTEGER NOT NULL,  -- of those, the ones the LLM found to carry ESG content, i.e. the rows of `articles`
    model_version TEXT NOT NULL,
    updated_at    TEXT NOT NULL      -- UTC, the last hour that added articles or checked the day
);

CREATE TABLE IF NOT EXISTS processed (  -- every article that went through the prefilter (and the LLM when it passed), kept or not, so that no article is processed twice
    id            TEXT PRIMARY KEY,
    body_hash     TEXT NOT NULL UNIQUE,
    report_date   TEXT NOT NULL,
    student_score REAL NOT NULL,
    passed        INTEGER NOT NULL CHECK (passed IN (0, 1)),
    esg           INTEGER NOT NULL CHECK (esg IN (0, 1))  -- 1 for the rows of `articles`
);
CREATE INDEX IF NOT EXISTS processed_report_date ON processed (report_date);

CREATE TABLE IF NOT EXISTS articles (  -- only articles with ESG content; the text of an article is not kept
    id            TEXT PRIMARY KEY,
    report_date   TEXT NOT NULL REFERENCES reports (report_date) ON DELETE CASCADE,
    title         TEXT NOT NULL,
    source        TEXT,
    url           TEXT NOT NULL,
    published_at  TEXT NOT NULL,
    scope         TEXT NOT NULL CHECK (scope IN ('company', 'industry', 'general')),
    impact_type   TEXT NOT NULL CHECK (impact_type IN ('opportunity', 'risk', 'cannot_distinguish')),
    summary       TEXT NOT NULL,
    student_score REAL NOT NULL,
    body_hash     TEXT NOT NULL UNIQUE  -- the same text is stored once, whatever day it comes again
);
CREATE INDEX IF NOT EXISTS articles_report_date ON articles (report_date, published_at);

CREATE TABLE IF NOT EXISTS article_issues (  -- 1 to 3 per article; rank 1 is the most relevant
    article_id TEXT    NOT NULL REFERENCES articles (id) ON DELETE CASCADE,
    issue_id   TEXT    NOT NULL REFERENCES issues (id),
    rank       INTEGER NOT NULL,
    PRIMARY KEY (article_id, issue_id)
);
CREATE INDEX IF NOT EXISTS article_issues_issue ON article_issues (issue_id);

INSERT OR IGNORE INTO issues (id, name, pillar) VALUES
    ('carbon_emissions', 'Carbon Emissions', 'E'),
    ('product_carbon_footprint', 'Product Carbon Footprint', 'E'),
    ('financing_environmental_impact', 'Financing Environmental Impact', 'E'),
    ('climate_change_vulnerability', 'Climate Change Vulnerability', 'E'),
    ('water_stress', 'Water Stress', 'E'),
    ('biodiversity_land_use', 'Biodiversity & Land Use', 'E'),
    ('raw_material_sourcing', 'Raw Material Sourcing', 'E'),
    ('toxic_emissions_waste', 'Toxic Emissions & Waste', 'E'),
    ('packaging_material_waste', 'Packaging Material & Waste', 'E'),
    ('electronic_waste', 'Electronic Waste', 'E'),
    ('opportunities_in_clean_tech', 'Opportunities in Clean Tech', 'E'),
    ('opportunities_in_green_building', 'Opportunities in Green Building', 'E'),
    ('opportunities_in_renewable_energy', 'Opportunities in Renewable Energy', 'E'),
    ('labor_management', 'Labor Management', 'S'),
    ('health_safety', 'Health & Safety', 'S'),
    ('human_capital_development', 'Human Capital Development', 'S'),
    ('supply_chain_labor_standards', 'Supply Chain Labor Standards', 'S'),
    ('product_safety_quality', 'Product Safety & Quality', 'S'),
    ('chemical_safety', 'Chemical Safety', 'S'),
    ('consumer_financial_protection', 'Consumer Financial Protection', 'S'),
    ('privacy_data_security', 'Privacy & Data Security', 'S'),
    ('responsible_investment', 'Responsible Investment', 'S'),
    ('health_demographic_risk', 'Health & Demographic Risk', 'S'),
    ('controversial_sourcing', 'Controversial Sourcing', 'S'),
    ('community_relations', 'Community Relations', 'S'),
    ('access_to_communications', 'Access to Communications', 'S'),
    ('access_to_finance', 'Access to Finance', 'S'),
    ('access_to_health_care', 'Access to Health Care', 'S'),
    ('opportunities_in_nutrition_health', 'Opportunities in Nutrition & Health', 'S'),
    ('ownership_control', 'Ownership & Control', 'G'),
    ('board', 'Board', 'G'),
    ('pay', 'Pay', 'G'),
    ('accounting', 'Accounting', 'G'),
    ('business_ethics', 'Business Ethics', 'G'),
    ('tax_transparency', 'Tax Transparency', 'G');
