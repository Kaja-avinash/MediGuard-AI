"""
MediGuard AI — SQLite Medical Knowledge Tool
=============================================
Structured retrieval from the local medical knowledge database.

Responsibilities:
  - Schema creation (drugs, interactions, lab_reference, icd_codes)
  - Database seeding with validated clinical reference data
  - Smart query routing to the appropriate table(s)
  - Converting SQL results to EvidenceItem / ToolResult objects
  - Connection management and query safety

Tables:
  drugs          → Drug information, dosing, warnings, contraindications
  interactions   → Drug-drug interaction pairs with severity + management
  lab_reference  → Normal reference ranges for common laboratory tests
  icd_codes      → ICD-10 diagnosis codes with treatment notes

Author: MediGuard AI System
Python: 3.10+
"""

from __future__ import annotations

import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

from loguru import logger

from src.agent.config import get_config
from src.agent.models import EvidenceItem, ToolName, ToolResult


# ===========================================================================
# SCHEMA DEFINITIONS
# ===========================================================================

_DDL_DRUGS = """
CREATE TABLE IF NOT EXISTS drugs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    name                TEXT NOT NULL COLLATE NOCASE,
    generic_name        TEXT COLLATE NOCASE,
    brand_names         TEXT,
    drug_class          TEXT,
    mechanism           TEXT,
    indications         TEXT,
    dosage_adult        TEXT,
    dosage_renal        TEXT,
    dosage_hepatic      TEXT,
    contraindications   TEXT,
    side_effects        TEXT,
    warnings            TEXT,
    pregnancy_category  TEXT,
    monitoring          TEXT,
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_drugs_name       ON drugs (name);
CREATE INDEX IF NOT EXISTS idx_drugs_class      ON drugs (drug_class);
CREATE INDEX IF NOT EXISTS idx_drugs_generic    ON drugs (generic_name);
"""

_DDL_INTERACTIONS = """
CREATE TABLE IF NOT EXISTS interactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_a          TEXT NOT NULL COLLATE NOCASE,
    drug_b          TEXT NOT NULL COLLATE NOCASE,
    severity        TEXT NOT NULL CHECK (severity IN ('major','moderate','minor','contraindicated')),
    mechanism       TEXT,
    clinical_effect TEXT NOT NULL,
    management      TEXT NOT NULL,
    evidence_level  TEXT DEFAULT 'established',
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_interactions_drug_a ON interactions (drug_a);
CREATE INDEX IF NOT EXISTS idx_interactions_drug_b ON interactions (drug_b);
"""

_DDL_LAB_REFERENCE = """
CREATE TABLE IF NOT EXISTS lab_reference (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    test_name               TEXT NOT NULL COLLATE NOCASE,
    test_code               TEXT,
    specimen                TEXT DEFAULT 'Serum',
    normal_min_adult        REAL,
    normal_max_adult        REAL,
    normal_min_male         REAL,
    normal_max_male         REAL,
    normal_min_female       REAL,
    normal_max_female       REAL,
    unit                    TEXT NOT NULL,
    critical_low            REAL,
    critical_high           REAL,
    clinical_significance   TEXT,
    interfering_factors     TEXT,
    panel                   TEXT,
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_lab_name  ON lab_reference (test_name);
CREATE INDEX IF NOT EXISTS idx_lab_panel ON lab_reference (panel);
"""

_DDL_ICD_CODES = """
CREATE TABLE IF NOT EXISTS icd_codes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    code            TEXT NOT NULL UNIQUE COLLATE NOCASE,
    description     TEXT NOT NULL,
    category        TEXT,
    chapter         TEXT,
    treatment_notes TEXT,
    related_codes   TEXT,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_icd_code        ON icd_codes (code);
CREATE INDEX IF NOT EXISTS idx_icd_description ON icd_codes (description);
"""


# ===========================================================================
# SEED DATA
# ===========================================================================

_SEED_DRUGS: list[dict[str, str]] = [
    {
        "name": "Metformin",
        "generic_name": "Metformin Hydrochloride",
        "brand_names": "Glucophage, Glumetza, Fortamet, Riomet",
        "drug_class": "Biguanide antidiabetic agent",
        "mechanism": "Decreases hepatic glucose production (gluconeogenesis), decreases intestinal "
                     "glucose absorption, and increases insulin sensitivity by improving peripheral "
                     "glucose uptake and utilization. Activates AMP-activated protein kinase (AMPK).",
        "indications": "Type 2 diabetes mellitus (first-line therapy); off-label: polycystic ovary syndrome "
                       "(PCOS), prevention of type 2 diabetes in high-risk patients, gestational diabetes.",
        "dosage_adult": "Initial: 500 mg twice daily or 850 mg once daily with meals. "
                        "Titrate: increase by 500 mg weekly. Maximum: 2550 mg/day in divided doses.",
        "dosage_renal": "eGFR 45-60: use with caution, monitor closely. "
                        "eGFR 30-44: contraindicated per FDA labeling. "
                        "eGFR <30: absolute contraindication (risk of lactic acidosis). "
                        "Hold 48 hours before/after iodinated contrast administration.",
        "dosage_hepatic": "Avoid in hepatic impairment due to increased risk of lactic acidosis.",
        "contraindications": "eGFR <30 mL/min/1.73m2; acute or chronic metabolic acidosis including "
                              "diabetic ketoacidosis; hypersensitivity to metformin; scheduled iodinated "
                              "contrast (hold 48h).",
        "side_effects": "Common: nausea, vomiting, diarrhea, abdominal pain, metallic taste (dose-related, "
                        "transient). Rare but serious: lactic acidosis (rare, 0.03/1000 patient-years). "
                        "Long-term: vitamin B12 deficiency (check annually).",
        "warnings": "BLACK BOX WARNING: Lactic acidosis — rare but fatal. Hold in patients with: "
                    "renal impairment (eGFR <45), heart failure, hepatic impairment, excessive alcohol use, "
                    "dehydration, sepsis, iodinated contrast administration. Monitor B12 annually.",
        "pregnancy_category": "B — generally considered safe in pregnancy for gestational diabetes",
        "monitoring": "Renal function (eGFR) at baseline and annually; serum B12 annually; "
                      "HbA1c every 3 months until stable, then every 6 months.",
    },
    {
        "name": "Warfarin",
        "generic_name": "Warfarin Sodium",
        "brand_names": "Coumadin, Jantoven",
        "drug_class": "Vitamin K antagonist anticoagulant",
        "mechanism": "Inhibits hepatic synthesis of vitamin K-dependent clotting factors (II, VII, IX, X) "
                     "and anticoagulant proteins C and S by competitively antagonizing vitamin K in the "
                     "carboxylation cycle. Effect onset delayed 36-72 hours.",
        "indications": "Venous thromboembolism (DVT, PE) — treatment and secondary prevention; "
                       "atrial fibrillation — stroke prevention; mechanical heart valve prophylaxis; "
                       "post-myocardial infarction — selected patients.",
        "dosage_adult": "Individualized; typical initiation 2-5 mg/day based on patient factors. "
                        "Adjust dose to achieve target INR. AF/DVT: INR 2.0-3.0. "
                        "Mechanical mitral valve: INR 2.5-3.5.",
        "dosage_renal": "No dose adjustment required, but use with extreme caution in severe renal "
                        "impairment (CrCl <10 mL/min) — increased bleeding risk due to accumulation "
                        "of active metabolites.",
        "dosage_hepatic": "Use with extreme caution in hepatic impairment; baseline coagulopathy "
                          "complicates INR monitoring and increases bleeding risk significantly.",
        "contraindications": "Active pathological bleeding; hemorrhagic stroke; pregnancy (teratogenic — "
                              "warfarin embryopathy); recent CNS or ophthalmologic surgery; malignant "
                              "hypertension; bacterial endocarditis.",
        "side_effects": "Bleeding (major risk — GI, intracranial, retroperitoneal); skin necrosis "
                        "(rare, days 3-8, protein C deficiency); purple toe syndrome (cholesterol "
                        "microembolism); alopecia.",
        "warnings": "BLACK BOX WARNING: May cause major or fatal bleeding. Monitor INR regularly. "
                    "Numerous drug and food interactions. Vitamin K-rich foods (leafy greens) antagonize "
                    "warfarin — counsel patients to maintain consistent dietary intake.",
        "pregnancy_category": "X — contraindicated in pregnancy; causes warfarin embryopathy",
        "monitoring": "INR: daily-weekly initially, then monthly once stable. Signs of bleeding. "
                      "Pharmacogenomics: CYP2C9 and VKORC1 variants affect dosing requirements.",
    },
    {
        "name": "Aspirin",
        "generic_name": "Acetylsalicylic Acid",
        "brand_names": "Bayer Aspirin, Ecotrin, Bufferin, Zorprin",
        "drug_class": "NSAID / Antiplatelet agent / Analgesic",
        "mechanism": "Irreversibly inhibits cyclooxygenase-1 (COX-1) and COX-2 enzymes, preventing "
                     "synthesis of thromboxane A2 (platelet aggregation) and prostaglandins "
                     "(inflammation, pain, fever). Antiplatelet effect lasts platelet lifetime (~7-10 days).",
        "indications": "Antiplatelet: cardiovascular event prevention (MI, stroke), ACS, post-CABG, "
                       "post-PCI. Analgesic/anti-inflammatory: mild-moderate pain, fever, arthritis. "
                       "Salicylate toxicity reversal: not applicable.",
        "dosage_adult": "Antiplatelet (CV prevention): 75-100 mg daily. "
                        "ACS (acute): 162-325 mg chewed immediately, then 75-100 mg daily. "
                        "Analgesia/anti-inflammatory: 325-650 mg every 4-6 hours (max 4000 mg/day). "
                        "Arthritis: 3000-6000 mg/day in divided doses.",
        "dosage_renal": "Caution in renal impairment — may worsen renal function and increase bleeding risk. "
                        "Avoid in advanced renal disease (GFR <10). High doses nephrotoxic.",
        "dosage_hepatic": "Avoid in severe hepatic impairment (risk of hepatotoxicity and coagulopathy).",
        "contraindications": "Allergy to salicylates or NSAIDs; children/teenagers with viral illness "
                              "(Reye syndrome risk); active peptic ulcer disease; hemophilia and bleeding "
                              "disorders; third trimester of pregnancy.",
        "side_effects": "GI: nausea, dyspepsia, peptic ulceration, GI bleeding. Bleeding: surgical risk. "
                        "Hypersensitivity: aspirin-exacerbated respiratory disease (AERD). "
                        "Tinnitus and hearing loss at high doses. Reye syndrome in children with viral illness.",
        "warnings": "GI bleeding risk — particularly in elderly, concurrent NSAID use, corticosteroids, "
                    "or anticoagulants. Avoid in children with viral infections (Reye syndrome). "
                    "Discontinue 7-10 days before elective surgery (irreversible platelet inhibition).",
        "pregnancy_category": "C (first/second trimester), D (third trimester — fetal ductus arteriosus closure)",
        "monitoring": "No routine lab monitoring for low-dose antiplatelet use. "
                      "High-dose therapy: salicylate levels, renal function, CBC for GI bleeding.",
    },
    {
        "name": "Insulin Glargine",
        "generic_name": "Insulin Glargine (rDNA origin)",
        "brand_names": "Lantus, Basaglar, Toujeo",
        "drug_class": "Long-acting basal insulin analog",
        "mechanism": "Binds to insulin receptors, stimulating peripheral glucose uptake (especially "
                     "skeletal muscle), suppressing hepatic glucose production, inhibiting lipolysis "
                     "and proteolysis. Glargine precipitates at physiologic pH providing slow, "
                     "peakless absorption (~24-hour duration).",
        "indications": "Type 1 diabetes mellitus (basal insulin component); "
                       "Type 2 diabetes mellitus (add-on when oral agents insufficient).",
        "dosage_adult": "T1DM: 0.2-0.4 units/kg/day subcutaneous once daily. "
                        "T2DM: 10 units/day subcutaneous once daily (bedtime), titrate by 2 units "
                        "every 3 days targeting fasting glucose 80-130 mg/dL. "
                        "Toujeo: 1.5x dose conversion from Lantus.",
        "dosage_renal": "Use with caution in renal impairment — decreased insulin clearance may require "
                        "dose reduction. Monitor blood glucose more frequently. "
                        "Severe renal impairment: reduce dose, monitor closely.",
        "dosage_hepatic": "Hepatic impairment reduces insulin degradation — dose reduction may be required. "
                          "Monitor glucose frequently.",
        "contraindications": "Hypoglycemia episodes (hold/adjust dose); "
                              "hypersensitivity to insulin glargine or excipients.",
        "side_effects": "Hypoglycemia (most common and serious); injection site reactions (lipodystrophy, "
                        "pruritus); weight gain; hypokalemia; sodium retention; edema.",
        "warnings": "Hypoglycemia — most common and dangerous complication; "
                    "risk increased with missed meals, excessive exercise, renal/hepatic impairment, "
                    "dose errors. Never mix in same syringe with other insulins. "
                    "Concentration confusion: Toujeo (300 units/mL) vs Lantus (100 units/mL).",
        "pregnancy_category": "B — considered safe in pregnancy; used for gestational diabetes",
        "monitoring": "Fasting blood glucose daily; HbA1c every 3 months; "
                      "serum potassium in at-risk patients; weight; lipohypertrophy at injection sites.",
    },
    {
        "name": "Lisinopril",
        "generic_name": "Lisinopril",
        "brand_names": "Zestril, Prinivil, Qbrelis",
        "drug_class": "ACE inhibitor (Angiotensin-Converting Enzyme Inhibitor)",
        "mechanism": "Inhibits ACE, preventing conversion of angiotensin I to angiotensin II, "
                     "a potent vasoconstrictor. Also inhibits bradykinin degradation (potentiates "
                     "vasodilation). Net effect: vasodilation, decreased aldosterone secretion, "
                     "reduced preload and afterload, natriuresis.",
        "indications": "Hypertension (first-line); heart failure with reduced ejection fraction (HFrEF); "
                       "post-acute MI with LV dysfunction; diabetic nephropathy with proteinuria; "
                       "CKD with proteinuria (renoprotective).",
        "dosage_adult": "Hypertension: initial 10 mg daily; usual 20-40 mg daily; maximum 80 mg/day. "
                        "Heart failure: initial 2.5-5 mg daily; target 20-40 mg daily as tolerated. "
                        "Post-MI: start 5 mg within 24h, then 5 mg after 24h, 10 mg after 48h, "
                        "then 10 mg daily for 6 weeks.",
        "dosage_renal": "CrCl 10-30: initial dose 2.5-5 mg daily (HTN); 2.5 mg daily (HF). "
                        "CrCl <10/dialysis: initial dose 2.5 mg daily — titrate with caution. "
                        "Hyperkalemia and acute kidney injury risk: monitor K+ and creatinine closely.",
        "dosage_hepatic": "No formal dose adjustment required, but use with caution — "
                          "reduced hepatic conversion of prodrug forms (note: lisinopril is active drug, "
                          "not a prodrug, so hepatic effect is less critical than enalapril).",
        "contraindications": "History of ACE inhibitor-induced angioedema; hereditary or idiopathic "
                              "angioedema; concurrent aliskiren use in diabetes or GFR <60; "
                              "pregnancy (causes fetal renal dysgenesis — Category D/X); "
                              "concomitant sacubitril/valsartan (36-hour washout required).",
        "side_effects": "Dry cough (10-15% — bradykinin-mediated, class effect); angioedema "
                        "(rare but life-threatening — airway); hyperkalemia; acute kidney injury "
                        "(particularly with bilateral renal artery stenosis); first-dose hypotension; "
                        "teratogenicity.",
        "warnings": "BLACK BOX WARNING: Fetal toxicity — discontinue immediately if pregnancy detected. "
                    "Angioedema: may occur at any time; upper airway involvement can be fatal. "
                    "Hyperkalemia risk with K+ supplements, K+-sparing diuretics, NSAIDs. "
                    "Acute kidney injury: monitor within 1-2 weeks of initiation.",
        "pregnancy_category": "D (2nd/3rd trimester), C (1st trimester) — avoid; fetal renal toxicity",
        "monitoring": "Blood pressure, renal function and electrolytes (K+, Cr) within 1-2 weeks of "
                      "initiation, then every 3-6 months. Urinalysis for proteinuria in CKD patients.",
    },
    {
        "name": "Atorvastatin",
        "generic_name": "Atorvastatin Calcium",
        "brand_names": "Lipitor",
        "drug_class": "HMG-CoA reductase inhibitor (Statin)",
        "mechanism": "Competitively inhibits HMG-CoA reductase, the rate-limiting enzyme in hepatic "
                     "cholesterol synthesis. Decreases hepatic cholesterol, upregulates LDL receptors, "
                     "increases LDL clearance. Also reduces VLDL, IDL, and has pleiotropic "
                     "anti-inflammatory and plaque-stabilizing effects.",
        "indications": "Primary hypercholesterolemia; mixed dyslipidemia; prevention of cardiovascular "
                       "events (primary and secondary); familial hypercholesterolemia; "
                       "reduction of TG in hypertriglyceridemia.",
        "dosage_adult": "Starting: 10-20 mg once daily (evening preferred for maximum LDL reduction). "
                        "High-intensity statin therapy: 40-80 mg once daily. "
                        "Target: ≥50% LDL reduction (high-intensity) or LDL <70 mg/dL (high CV risk).",
        "dosage_renal": "No dose adjustment needed in renal impairment — atorvastatin is primarily "
                        "hepatically metabolized; <2% excreted renally.",
        "dosage_hepatic": "Contraindicated in active liver disease or unexplained persistent LFT elevations "
                          ">3x ULN. Start with lowest dose in mild hepatic impairment with monitoring.",
        "contraindications": "Active hepatic disease; unexplained persistent LFT elevation >3x ULN; "
                              "pregnancy and breastfeeding (teratogenic); "
                              "concomitant potent CYP3A4 inhibitors (clarithromycin, itraconazole).",
        "side_effects": "Myopathy (myalgia, myositis, rhabdomyolysis — rare); "
                        "hepatotoxicity (LFT elevation — rare); new-onset diabetes (modest risk); "
                        "GI symptoms; cognitive effects (rare, reversible).",
        "warnings": "Myopathy and rhabdomyolysis risk — increased with: high dose, older age, "
                    "renal impairment, hypothyroidism, cyclosporine, gemfibrozil, niacin, CYP3A4 inhibitors. "
                    "Hold statin for 7 days perioperatively for major surgery. Monitor CK if myalgia.",
        "pregnancy_category": "X — contraindicated; cholesterol synthesis required for fetal development",
        "monitoring": "Fasting lipid panel 4-12 weeks after initiation/dose change, then annually. "
                      "LFTs at baseline; repeat only if symptoms. CK if myalgia occurs.",
    },
    {
        "name": "Amiodarone",
        "generic_name": "Amiodarone Hydrochloride",
        "brand_names": "Pacerone, Nexterone (IV)",
        "drug_class": "Class III antiarrhythmic (also Classes I, II, IV properties)",
        "mechanism": "Blocks cardiac potassium channels (Ikr, Iks) prolonging action potential and "
                     "refractory period (Class III). Also blocks sodium channels (Class I), "
                     "non-competitive beta-blockade (Class II), and calcium channels (Class IV). "
                     "Contains ~37% iodine by weight.",
        "indications": "Life-threatening recurrent VF/VT; AF rate/rhythm control (second-line); "
                       "AF conversion to sinus rhythm; HF with reduced EF and recurrent VT/VF.",
        "dosage_adult": "VF/pulseless VT (ACLS): 300 mg IV bolus, then 150 mg IV. "
                        "AF (oral loading): 800-1600 mg/day for 1-3 weeks, then 400 mg/day for 4 weeks, "
                        "then maintenance 100-200 mg/day. Maximum: 400 mg/day maintenance.",
        "dosage_renal": "No dose adjustment required in renal impairment. "
                        "Amiodarone and its metabolite (desethylamiodarone) are not renally eliminated.",
        "dosage_hepatic": "Use with caution in severe hepatic impairment — primarily hepatically metabolized. "
                          "Monitor LFTs.",
        "contraindications": "Sinus node dysfunction / sick sinus syndrome (without pacemaker); "
                              "second/third degree AV block (without pacemaker); iodine hypersensitivity; "
                              "thyroid disorders; cardiogenic shock; bradycardia causing syncope.",
        "side_effects": "Pulmonary toxicity (1-17%, potentially fatal); thyroid dysfunction "
                        "(hypothyroidism or hyperthyroidism); hepatotoxicity; photosensitivity (blue-gray "
                        "skin discoloration); corneal microdeposits (nearly universal); peripheral neuropathy; "
                        "bradycardia; QT prolongation (Torsades risk).",
        "warnings": "BLACK BOX WARNING: Pulmonary toxicity, hepatic toxicity, and pro-arrhythmic effects. "
                    "Extremely long half-life (40-55 days). Drug interactions: elevates digoxin, warfarin "
                    "(INR), and many other drugs via CYP inhibition. Annual monitoring essential.",
        "pregnancy_category": "D — fetal thyroid dysfunction, neonatal bradycardia",
        "monitoring": "PFTs, CXR at baseline and annually; TFTs every 3-6 months; LFTs every 6 months; "
                      "ophthalmology annually; ECG (QTc, PR interval); INR if on warfarin.",
    },
    {
        "name": "Digoxin",
        "generic_name": "Digoxin",
        "brand_names": "Lanoxin, Digitek",
        "drug_class": "Cardiac glycoside",
        "mechanism": "Inhibits Na+/K+-ATPase pump, increasing intracellular Na+ and Ca2+ (positive "
                     "inotrope). Increases vagal tone, slowing AV nodal conduction (rate control). "
                     "Narrow therapeutic index with significant toxicity risk.",
        "indications": "Heart failure with reduced EF (HFrEF) — symptom control add-on; "
                       "atrial fibrillation/flutter — ventricular rate control (not rhythm control).",
        "dosage_adult": "AF rate control: 0.125-0.25 mg daily (maintenance). "
                        "HF: 0.125-0.25 mg daily. "
                        "Therapeutic range: 0.5-0.9 ng/mL (for HF); 0.8-2.0 ng/mL (historical, now avoided).",
        "dosage_renal": "Dose reduction required — digoxin is ~70% renally eliminated. "
                        "CrCl 10-50: 25-75% of normal dose. CrCl <10: 10-25% of normal dose. "
                        "Hemodialysis: supplement dose not needed.",
        "dosage_hepatic": "No dose adjustment needed (minimal hepatic metabolism).",
        "contraindications": "Ventricular fibrillation; accessory pathway conduction disorders "
                              "(WPW syndrome — can accelerate conduction); second/third degree AV block "
                              "without pacemaker; hypersensitivity.",
        "side_effects": "Toxicity: nausea, vomiting, anorexia, visual disturbances (yellow-green halos), "
                        "bradyarrhythmias, AV block, ventricular ectopy. Electrolyte disturbances "
                        "(hypokalemia, hypomagnesemia) increase toxicity risk significantly.",
        "warnings": "Narrow therapeutic index — toxicity occurs at levels slightly above therapeutic. "
                    "Hypokalemia dramatically increases toxicity risk. "
                    "Numerous drug interactions: amiodarone, verapamil, quinidine all increase digoxin levels. "
                    "Hold if HR <60 bpm; check serum digoxin level and potassium.",
        "pregnancy_category": "C — crosses placenta; use only if clearly needed",
        "monitoring": "Serum digoxin level (trough, 6-8 hours post-dose; target 0.5-0.9 ng/mL for HF); "
                      "renal function; serum potassium and magnesium; ECG; heart rate.",
    },
    {
        "name": "Furosemide",
        "generic_name": "Furosemide",
        "brand_names": "Lasix",
        "drug_class": "Loop diuretic",
        "mechanism": "Inhibits the Na-K-2Cl cotransporter (NKCC2) in the thick ascending limb of the "
                     "loop of Henle, blocking reabsorption of NaCl. Increases excretion of Na, K, Cl, "
                     "Mg, Ca, and free water. Also causes venodilation, reducing preload acutely.",
        "indications": "Edema (HF, cirrhosis, nephrotic syndrome, CKD); "
                       "acute pulmonary edema (IV emergency); hypertension (resistant); "
                       "hypercalcemia of malignancy; forced diuresis (poisoning).",
        "dosage_adult": "Oral: 20-80 mg once or twice daily (initial); maximum 600 mg/day. "
                        "IV: 20-40 mg slow IVP (over 1-2 min); maximum single IV dose 80-100 mg. "
                        "Acute pulmonary edema: 40-80 mg IV immediately.",
        "dosage_renal": "Higher doses required in CKD as secretion into nephron is reduced. "
                        "CKD stage 3-4: 40-120 mg/day. ESRD: 80-160 mg/day or more. "
                        "Often combined with thiazide for synergistic diuresis in resistant edema.",
        "dosage_hepatic": "Use with extreme caution in hepatic cirrhosis — may precipitate hepatic "
                          "encephalopathy and hyponatremia. Start with low doses.",
        "contraindications": "Anuria (except for emergency use); hypersensitivity to furosemide "
                              "or sulfonamides (cross-reactivity, controversial); "
                              "severe electrolyte depletion (hypokalemia, hyponatremia).",
        "side_effects": "Electrolyte disturbances: hypokalemia, hyponatremia, hypomagnesemia, "
                        "hypocalcemia; metabolic alkalosis; ototoxicity (high doses, IV, especially "
                        "with aminoglycosides); hyperuricemia (gout); prerenal azotemia; "
                        "sulfonamide hypersensitivity.",
        "warnings": "Hypokalemia — major risk; monitor and supplement K+ as needed. "
                    "Ototoxicity risk increased with rapid IV infusion (>4 mg/min) or concurrent "
                    "aminoglycosides. Hypokalemia potentiates digoxin toxicity — critical interaction. "
                    "Volume depletion and prerenal azotemia.",
        "pregnancy_category": "C — use only if benefit outweighs risk",
        "monitoring": "Electrolytes (K+, Na+, Mg2+), BUN/creatinine, blood pressure, urine output; "
                      "weight daily in hospitalized patients; hearing in high-dose IV therapy.",
    },
    {
        "name": "Clopidogrel",
        "generic_name": "Clopidogrel Bisulfate",
        "brand_names": "Plavix",
        "drug_class": "Thienopyridine antiplatelet agent (P2Y12 receptor antagonist)",
        "mechanism": "Irreversibly inhibits the P2Y12 subtype of ADP receptor on platelets, preventing "
                     "ADP-mediated platelet activation and aggregation. Prodrug requiring hepatic "
                     "activation by CYP2C19 (loss-of-function variants reduce efficacy significantly).",
        "indications": "ACS (NSTEMI, STEMI) — dual antiplatelet therapy with aspirin; "
                       "PCI with stent (drug-eluting: 12 months; bare metal: 1 month); "
                       "secondary prevention in ischemic stroke/TIA; peripheral arterial disease.",
        "dosage_adult": "ACS loading dose: 300-600 mg once. Maintenance: 75 mg once daily. "
                        "Secondary stroke prevention: 75 mg once daily.",
        "dosage_renal": "No dose adjustment needed in mild-to-moderate renal impairment. "
                        "Use with caution in severe CKD (<15 mL/min) — limited data.",
        "dosage_hepatic": "Contraindicated in severe hepatic impairment (reduced prodrug activation, "
                          "increased bleeding risk).",
        "contraindications": "Active pathological bleeding; severe hepatic impairment; "
                              "hypersensitivity to clopidogrel.",
        "side_effects": "Bleeding (major: intracranial, GI); dyspepsia; TTP (thrombotic "
                        "thrombocytopenic purpura — rare but life-threatening); rash.",
        "warnings": "BLACK BOX WARNING: Reduced efficacy in CYP2C19 poor metabolizers — consider "
                    "alternative agents (prasugrel, ticagrelor) or pharmacogenomic testing. "
                    "PPIs (especially omeprazole) may reduce antiplatelet effect via CYP2C19 inhibition. "
                    "Hold 5-7 days before elective surgery.",
        "pregnancy_category": "B — use only if clearly indicated",
        "monitoring": "Signs of bleeding; CBC periodically; consider CYP2C19 genotyping in high-risk patients.",
    },
    {
        "name": "Omeprazole",
        "generic_name": "Omeprazole Magnesium",
        "brand_names": "Prilosec, Losec",
        "drug_class": "Proton pump inhibitor (PPI)",
        "mechanism": "Irreversibly inhibits the H+/K+-ATPase enzyme (proton pump) in gastric parietal "
                     "cells, blocking the final step of gastric acid secretion. Requires prodrug "
                     "activation in acidic environment. Reduces gastric pH >90% for 24 hours.",
        "indications": "GERD; erosive esophagitis; peptic ulcer disease (active or prophylaxis); "
                       "H. pylori eradication (triple/quadruple therapy); Zollinger-Ellison syndrome; "
                       "GI prophylaxis with NSAIDs/aspirin in high-risk patients; stress ulcer prophylaxis.",
        "dosage_adult": "GERD: 20 mg once daily before breakfast for 4-8 weeks. "
                        "Erosive esophagitis: 20-40 mg daily for 4-8 weeks, then 20 mg maintenance. "
                        "H. pylori: 20 mg twice daily with antibiotics for 10-14 days. "
                        "Zollinger-Ellison: 60 mg/day initially, up to 120 mg/day.",
        "dosage_renal": "No dose adjustment required in renal impairment.",
        "dosage_hepatic": "Moderate-to-severe hepatic impairment: maximum 20 mg/day (reduced metabolism).",
        "contraindications": "Hypersensitivity to omeprazole or substituted benzimidazoles; "
                              "concurrent rilpivirine or nelfinavir.",
        "side_effects": "Headache; diarrhea; abdominal pain. Long-term (>1 year): "
                        "hypomagnesemia; Clostridioides difficile-associated diarrhea; "
                        "hip/spine fractures; vitamin B12 deficiency; SIBO (small intestinal bacterial overgrowth); "
                        "community-acquired pneumonia risk.",
        "warnings": "CYP2C19 inhibitor — reduces clopidogrel antiplatelet efficacy significantly "
                    "(use pantoprazole instead with clopidogrel). Long-term use risks: "
                    "hypomagnesemia (check Mg annually with long-term use), osteoporosis, "
                    "C. difficile. Limit use to shortest effective duration.",
        "pregnancy_category": "C — use only if clearly needed",
        "monitoring": "Serum magnesium in long-term therapy; H. pylori test-of-cure 4 weeks post-therapy; "
                      "reassess need for ongoing PPI use annually.",
    },
    {
        "name": "Levothyroxine",
        "generic_name": "Levothyroxine Sodium (T4)",
        "brand_names": "Synthroid, Levoxyl, Tirosint, Unithroid",
        "drug_class": "Thyroid hormone replacement",
        "mechanism": "Synthetic T4 (thyroxine) that is peripherally converted to active T3 "
                     "(triiodothyronine) by deiodinases. Binds thyroid hormone receptors, "
                     "regulating gene transcription involved in metabolism, growth, "
                     "cardiac function, and CNS development.",
        "indications": "Hypothyroidism (primary, secondary, tertiary); "
                       "thyroid-stimulating hormone (TSH) suppression therapy in thyroid cancer; "
                       "myxedema coma (high dose IV); congenital hypothyroidism.",
        "dosage_adult": "Hypothyroidism: 1.6 mcg/kg/day (average 100-125 mcg/day). "
                        "Elderly/cardiac disease: start 12.5-25 mcg/day, increase by 12.5-25 mcg every 4-6 weeks. "
                        "TSH suppression (thyroid cancer): dose to achieve TSH 0.1-0.5 mIU/L (differentiated) "
                        "or <0.1 mIU/L (high-risk).",
        "dosage_renal": "No dose adjustment required in renal impairment.",
        "dosage_hepatic": "Use with caution in hepatic impairment — metabolism altered.",
        "contraindications": "Uncorrected adrenal insufficiency (correct first — T4 increases cortisol metabolism); "
                              "recent acute MI (relative); thyrotoxicosis.",
        "side_effects": "Dose-related symptoms of hyperthyroidism: palpitations, tachycardia, AF (elderly), "
                        "tremor, insomnia, weight loss, diarrhea, heat intolerance, excessive sweating, "
                        "osteoporosis with long-term over-replacement.",
        "warnings": "Narrow therapeutic index — brand substitution not recommended without TSH recheck. "
                    "Numerous absorption interactions: administer on empty stomach, 30-60 min before food. "
                    "Calcium, iron, and antacids reduce absorption (4-hour separation). "
                    "Elderly patients: start low, titrate slowly — risk of AF and cardiac complications.",
        "pregnancy_category": "A — generally safe; requirements typically increase 30-50% in pregnancy",
        "monitoring": "TSH every 4-8 weeks after initiation/dose change, then annually once stable. "
                      "Free T4 in pregnancy. Bone density with long-term TSH-suppressive therapy.",
    },
    {
        "name": "Amlodipine",
        "generic_name": "Amlodipine Besylate",
        "brand_names": "Norvasc",
        "drug_class": "Dihydropyridine calcium channel blocker (CCB)",
        "mechanism": "Selectively blocks L-type voltage-gated calcium channels in vascular smooth "
                     "muscle and cardiac myocytes, causing vasodilation (primarily peripheral arteries). "
                     "Reduces systemic vascular resistance and blood pressure. "
                     "Minimal negative inotropic effect (unlike verapamil/diltiazem).",
        "indications": "Hypertension (first-line, especially in elderly and African American patients); "
                       "chronic stable angina; vasospastic (Prinzmetal) angina; "
                       "CAD risk reduction (CAMELOT trial).",
        "dosage_adult": "Hypertension: 5 mg once daily; may increase to 10 mg daily after 7-14 days. "
                        "Angina: 5-10 mg once daily. Elderly: start 2.5 mg daily.",
        "dosage_renal": "No dose adjustment required in renal impairment.",
        "dosage_hepatic": "Severe hepatic impairment: start 2.5 mg daily — reduced clearance.",
        "contraindications": "Hypersensitivity to amlodipine or dihydropyridines; "
                              "severe aortic stenosis (theoretical — reduced coronary perfusion pressure).",
        "side_effects": "Peripheral edema (dose-dependent, 10-15%); flushing; headache; "
                        "reflex tachycardia (mild); gingival hyperplasia; "
                        "dizziness; palpitations.",
        "warnings": "Peripheral edema is most common reason for discontinuation — not caused by fluid "
                    "retention but by vasodilation-induced capillary hydrostatic pressure. "
                    "Add ACE inhibitor (e.g., perindopril) to reduce edema. "
                    "Avoid in decompensated HF with reduced EF (worsens HF).",
        "pregnancy_category": "C — insufficient data; use only if benefit outweighs risk",
        "monitoring": "Blood pressure; heart rate; signs of peripheral edema; gingival overgrowth.",
    },
]

_SEED_INTERACTIONS: list[dict[str, str]] = [
    {
        "drug_a": "Warfarin", "drug_b": "Aspirin",
        "severity": "major",
        "mechanism": "Additive pharmacodynamic effect: warfarin inhibits clotting factor synthesis "
                     "while aspirin irreversibly inhibits platelet COX-1, reducing thromboxane A2-mediated "
                     "platelet aggregation. Additionally, aspirin can displace warfarin from plasma "
                     "protein binding sites (albumin), transiently increasing free warfarin.",
        "clinical_effect": "Significantly increased risk of major bleeding events including "
                           "gastrointestinal hemorrhage, intracranial bleeding, and surgical bleeding. "
                           "INR may increase when aspirin is initiated or dose is changed. "
                           "Risk particularly elevated at aspirin doses >100 mg/day.",
        "management": "Combination used intentionally in high-risk cardiovascular patients (e.g., ACS, "
                      "mechanical heart valves, recent stent). If combination is necessary, use lowest "
                      "effective aspirin dose (75-100 mg). Add GI protective agent (PPI). "
                      "Monitor INR frequently. Educate patient on bleeding signs. "
                      "Avoid combination for non-cardiac indications.",
    },
    {
        "drug_a": "Warfarin", "drug_b": "Amiodarone",
        "severity": "major",
        "mechanism": "Amiodarone and its active metabolite (desethylamiodarone) potently inhibit "
                     "CYP2C9 (primary warfarin S-enantiomer metabolism) and to a lesser extent CYP3A4. "
                     "Reduced warfarin clearance leads to accumulation. Effect persists weeks-months "
                     "after amiodarone discontinuation due to its extremely long half-life (40-55 days).",
        "clinical_effect": "INR can increase 2-4 fold, dramatically increasing major bleeding risk. "
                           "Effect is delayed (onset within 1-5 weeks of amiodarone initiation) "
                           "and prolonged (persists weeks-months after amiodarone is stopped).",
        "management": "When initiating amiodarone in a patient on warfarin: "
                      "reduce warfarin dose empirically by 30-50%. "
                      "Monitor INR weekly for first 1-2 months, then monthly. "
                      "When stopping amiodarone: warfarin dose may need to be increased over weeks-months. "
                      "Alert patient to monitor for bruising, blood in urine/stool.",
    },
    {
        "drug_a": "Metformin", "drug_b": "Iodinated Contrast",
        "severity": "major",
        "mechanism": "Iodinated contrast media can cause contrast-induced nephropathy (CIN), reducing "
                     "renal function. Metformin is renally eliminated, and impaired elimination leads "
                     "to accumulation. Elevated metformin levels increase risk of lactic acidosis "
                     "(rare but potentially fatal complication of biguanide toxicity).",
        "clinical_effect": "Risk of lactic acidosis — rare but potentially fatal. "
                           "Particularly elevated in patients with pre-existing renal impairment, "
                           "HF, liver disease, or those receiving large volumes of contrast.",
        "management": "Hold metformin for 48 hours before and after iodinated contrast administration. "
                      "Ensure adequate hydration. Restart only after confirming renal function "
                      "has returned to baseline (check creatinine 48h post-procedure). "
                      "Exception: in eGFR >60 and low-risk, some guidelines allow withholding "
                      "only on the day of the procedure and restarting 48h after.",
    },
    {
        "drug_a": "Digoxin", "drug_b": "Amiodarone",
        "severity": "major",
        "mechanism": "Amiodarone inhibits P-glycoprotein (the primary transport mechanism for digoxin "
                     "renal excretion) and reduces tubular secretion of digoxin. Additionally, "
                     "amiodarone displaces digoxin from tissue binding sites. Both mechanisms increase "
                     "serum digoxin levels by 50-100%.",
        "clinical_effect": "Serum digoxin levels increase by 50-100%, causing digoxin toxicity: "
                           "bradycardia, heart block, nausea/vomiting, visual disturbances (yellow-green halos), "
                           "and serious ventricular arrhythmias.",
        "management": "Reduce digoxin dose by 30-50% when initiating amiodarone. "
                      "Monitor serum digoxin levels closely (check within 1-2 weeks). "
                      "Target digoxin level: 0.5-0.9 ng/mL. "
                      "Monitor ECG, heart rate, and signs/symptoms of digoxin toxicity. "
                      "Consider whether digoxin is still necessary — many patients can be managed "
                      "with amiodarone alone for rate control.",
    },
    {
        "drug_a": "Lisinopril", "drug_b": "Potassium supplements",
        "severity": "moderate",
        "mechanism": "ACE inhibitors (lisinopril) block aldosterone secretion, reducing renal potassium "
                     "excretion (aldosterone normally promotes K+ loss in exchange for Na+). "
                     "Combined with exogenous potassium supplementation, additive hyperkalemia results.",
        "clinical_effect": "Hyperkalemia (serum K+ >5.5 mEq/L) — can cause dangerous cardiac arrhythmias "
                           "including ventricular fibrillation. Risk is increased in patients with "
                           "renal impairment, diabetes, elderly, and those also taking NSAIDs.",
        "management": "Monitor serum potassium within 1-2 weeks of initiating combination. "
                      "Avoid routine potassium supplementation unless documented hypokalemia. "
                      "Educate on low-potassium diet if needed. "
                      "Avoid concurrent K+-sparing diuretics, ARBs, NSAIDs where possible. "
                      "If K+ >5.5 mEq/L, reduce or discontinue K+ supplements; if K+ >6.0, "
                      "consider holding ACE inhibitor.",
    },
    {
        "drug_a": "Clopidogrel", "drug_b": "Omeprazole",
        "severity": "moderate",
        "mechanism": "Omeprazole is a potent inhibitor of CYP2C19, the enzyme required to convert "
                     "clopidogrel (prodrug) into its active thiol metabolite. Reduced conversion "
                     "results in decreased platelet inhibition. Effect is greatest with omeprazole "
                     "and esomeprazole; pantoprazole has minimal CYP2C19 inhibition.",
        "clinical_effect": "Reduced antiplatelet efficacy of clopidogrel — potentially increasing risk "
                           "of cardiovascular events (MI, stent thrombosis, ischemic stroke). "
                           "Pharmacodynamic studies show 40-50% reduction in platelet inhibition. "
                           "Clinical significance remains debated.",
        "management": "If GI protection is needed with clopidogrel, prefer pantoprazole over omeprazole. "
                      "For high-risk patients (CYP2C19 poor metabolizers), consider alternative "
                      "antiplatelets (prasugrel, ticagrelor) that do not require CYP2C19 activation. "
                      "Do not withhold PPI therapy if clinically indicated — GI bleeding risk often "
                      "outweighs theoretical antiplatelet reduction.",
    },
    {
        "drug_a": "Furosemide", "drug_b": "Digoxin",
        "severity": "moderate",
        "mechanism": "Furosemide causes urinary potassium and magnesium wasting. "
                     "Hypokalemia and hypomagnesemia directly sensitize the myocardium to "
                     "digoxin's toxic effects and reduce the threshold for digoxin-induced arrhythmias. "
                     "The Na+/K+-ATPase (digoxin's target) requires potassium for normal function.",
        "clinical_effect": "Furosemide-induced hypokalemia/hypomagnesemia increases the risk of "
                           "digoxin toxicity even when digoxin serum levels are within normal therapeutic range. "
                           "Manifestations: bradyarrhythmias, AV block, ventricular ectopy/tachycardia.",
        "management": "Monitor serum potassium and magnesium regularly in patients on both drugs. "
                      "Target K+ >4.0 mEq/L in digitalized patients. "
                      "Supplement potassium and magnesium aggressively (oral or IV if needed). "
                      "Consider adding a potassium-sparing diuretic (spironolactone) to the regimen. "
                      "Monitor digoxin levels and ECG.",
    },
    {
        "drug_a": "Warfarin", "drug_b": "Atorvastatin",
        "severity": "moderate",
        "mechanism": "Atorvastatin is a weak inhibitor of CYP2C9, the primary enzyme responsible for "
                     "metabolism of the pharmacologically active S-warfarin enantiomer. "
                     "Mild inhibition reduces warfarin clearance, potentially increasing INR.",
        "clinical_effect": "Modest INR elevation (typically 0.2-0.5 INR units) when atorvastatin is "
                           "initiated or dose is increased. Bleeding risk increase is generally small "
                           "but significant enough to require monitoring.",
        "management": "Monitor INR 1-2 weeks after initiating atorvastatin or changing dose. "
                      "Adjust warfarin dose if INR moves outside therapeutic range. "
                      "Rosuvastatin has a similar interaction; pravastatin and fluvastatin have less "
                      "interaction potential and may be preferred in patients with difficult-to-control INR.",
    },
    {
        "drug_a": "Insulin", "drug_b": "Beta-blockers",
        "severity": "moderate",
        "mechanism": "Non-selective beta-blockers (propranolol, carvedilol) block beta-2 adrenergic "
                     "receptors in the liver and pancreas that mediate glycogenolysis and glucagon "
                     "release — key counter-regulatory responses to hypoglycemia. "
                     "They also mask adrenergic hypoglycemia symptoms (tachycardia, tremor) "
                     "while preserving diaphoresis (sweating — mediated by acetylcholine).",
        "clinical_effect": "Prolonged hypoglycemia recovery (blunted gluconeogenesis/glycogenolysis). "
                           "Hypoglycemia symptom masking — patients may not recognize impending "
                           "severe hypoglycemia, delaying treatment. "
                           "Hypoglycemia-induced hypertension may occur.",
        "management": "Prefer cardioselective beta-1 selective agents (metoprolol, bisoprolol, atenolol) "
                      "when beta-blockade is required in insulin-treated diabetics — less beta-2 blockade. "
                      "Educate patients to recognize alternative hypoglycemia symptoms (sweating). "
                      "More frequent blood glucose monitoring. Consider dose adjustment if hypoglycemia "
                      "is frequent.",
    },
    {
        "drug_a": "Aspirin", "drug_b": "Ibuprofen",
        "severity": "moderate",
        "mechanism": "Ibuprofen competitively inhibits COX-1 at the same acetylation site where aspirin "
                     "irreversibly binds. When taken before or simultaneously with aspirin, ibuprofen "
                     "occupies COX-1 and prevents aspirin's irreversible acetylation, "
                     "blocking its lasting antiplatelet effect.",
        "clinical_effect": "Reduced antiplatelet efficacy of low-dose aspirin when ibuprofen is taken "
                           "concomitantly. Potentially increased cardiovascular event risk "
                           "in patients relying on aspirin for secondary prevention. "
                           "Effect is timing-dependent.",
        "management": "If NSAID is required in a patient on aspirin therapy: "
                      "take aspirin at least 30-60 minutes BEFORE ibuprofen to allow aspirin to "
                      "irreversibly bind COX-1 first. Alternatively, consider a non-NSAID analgesic "
                      "(acetaminophen). Celecoxib (COX-2 selective) does not interact with aspirin's "
                      "COX-1 binding site.",
    },
    {
        "drug_a": "ACE inhibitor", "drug_b": "ARB",
        "severity": "major",
        "mechanism": "Dual renin-angiotensin-aldosterone system (RAAS) blockade: ACE inhibitors "
                     "block conversion of Ang I to Ang II; ARBs block Ang II receptor (AT1). "
                     "Combined use provides more complete RAAS suppression but dramatically increases "
                     "risk of acute kidney injury, hyperkalemia, and hypotension.",
        "clinical_effect": "Significantly increased risk of: acute kidney injury (AKI), "
                           "severe hyperkalemia (life-threatening arrhythmias), and symptomatic hypotension. "
                           "ONTARGET trial demonstrated increased adverse renal events without "
                           "additional cardiovascular benefit.",
        "management": "AVOID routine combination — no clinical benefit and significantly higher harm. "
                      "Exception: some HF guidelines allow combination in selected patients unable to "
                      "tolerate mineralocorticoid antagonists, with close monitoring. "
                      "If used: intensive monitoring of K+, creatinine, and blood pressure required.",
    },
    {
        "drug_a": "Levothyroxine", "drug_b": "Calcium supplements",
        "severity": "moderate",
        "mechanism": "Calcium ions chelate levothyroxine in the GI tract, forming an insoluble complex "
                     "that significantly reduces levothyroxine absorption from the GI tract. "
                     "Effect is most pronounced when taken simultaneously.",
        "clinical_effect": "Reduced levothyroxine bioavailability (20-40% reduction when taken together), "
                           "leading to inadequate thyroid hormone replacement, hypothyroid symptoms, "
                           "and TSH elevation.",
        "management": "Separate levothyroxine and calcium supplements by at least 4 hours. "
                      "Administer levothyroxine on empty stomach 30-60 minutes before breakfast. "
                      "Same separation applies to: calcium antacids, iron supplements, aluminum hydroxide, "
                      "magnesium supplements, cholestyramine, sucralfate, and certain foods (soy, fiber).",
    },
    {
        "drug_a": "Metformin", "drug_b": "Alcohol",
        "severity": "moderate",
        "mechanism": "Alcohol inhibits lactate clearance by the liver and promotes lactate production, "
                     "impairs hepatic gluconeogenesis, and can cause dehydration/volume depletion. "
                     "Metformin also mildly inhibits lactate oxidation. Combined effect increases "
                     "lactate levels and raises risk of lactic acidosis.",
        "clinical_effect": "Increased risk of lactic acidosis (rare but life-threatening). "
                           "Also: enhanced hypoglycemic effect of metformin; "
                           "alcohol can mask hypoglycemia symptoms; "
                           "alcohol use may cause erratic eating patterns worsening glucose control.",
        "management": "Advise patients to limit alcohol consumption. "
                      "Avoid binge drinking entirely — acute heavy alcohol use significantly raises "
                      "lactic acidosis risk. Hold metformin in patients hospitalized for acute illness "
                      "or dehydration. Counsel on risks at each visit.",
    },
    {
        "drug_a": "Warfarin", "drug_b": "NSAIDs",
        "severity": "major",
        "mechanism": "NSAIDs inhibit platelet COX-1 (antiplatelet effect), irritate GI mucosa "
                     "(increasing GI bleeding risk), and may displace warfarin from protein binding. "
                     "Some NSAIDs (phenylbutazone, piroxicam) also inhibit CYP2C9, increasing "
                     "warfarin levels.",
        "clinical_effect": "Substantially increased risk of major bleeding, particularly GI bleeding. "
                           "Risk is synergistic: impaired platelet function + anticoagulation + "
                           "GI mucosal injury = significantly elevated hemorrhage risk.",
        "management": "AVOID combination where possible — high-risk combination. "
                      "If NSAID is absolutely required: use shortest course, lowest dose, add PPI. "
                      "Monitor INR more frequently. "
                      "Consider acetaminophen for analgesia — does not inhibit platelets. "
                      "Note: acetaminophen at doses >2 g/day can still modestly elevate INR.",
    },
    {
        "drug_a": "Lisinopril", "drug_b": "NSAIDs",
        "severity": "moderate",
        "mechanism": "NSAIDs inhibit prostaglandin synthesis in the kidney, reducing renal blood flow "
                     "and GFR (prostaglandins are vasodilatory in the kidney). This opposes the "
                     "antihypertensive mechanism of ACE inhibitors and reduces their renoprotective effect. "
                     "Combined RAAS blockade + NSAID is the 'triple whammy' combination (ACE+ARB+NSAID "
                     "being the most hazardous).",
        "clinical_effect": "Reduced antihypertensive efficacy of lisinopril (BP may rise). "
                           "Significantly increased risk of acute kidney injury, "
                           "particularly with concurrent diuretic use ('triple whammy'). "
                           "Worsening renal function in CKD patients.",
        "management": "Avoid routine concurrent use — particularly in elderly, CKD, or dehydrated patients. "
                      "If NSAID necessary: use for shortest possible duration, ensure adequate hydration, "
                      "monitor renal function and blood pressure within 1-2 weeks. "
                      "Consider acetaminophen as safer alternative for analgesia.",
    },
]

_SEED_LAB_REFERENCE: list[dict[str, Any]] = [
    # CBC Panel
    {"test_name": "White Blood Cell Count (WBC)", "test_code": "WBC", "specimen": "Whole blood (EDTA)",
     "normal_min_adult": 4.5, "normal_max_adult": 11.0,
     "normal_min_male": 4.5, "normal_max_male": 11.0, "normal_min_female": 4.5, "normal_max_female": 11.0,
     "unit": "x10³/µL", "critical_low": 2.0, "critical_high": 30.0, "panel": "CBC",
     "clinical_significance": "Elevated (leukocytosis): infection, inflammation, leukemia, steroids, physiologic stress. "
                              "Decreased (leukopenia): viral infection, bone marrow suppression, chemotherapy, autoimmune, HIV.",
     "interfering_factors": "Exercise, stress, corticosteroids cause transient elevation. Chemotherapy, immunosuppressants cause decrease."},
    {"test_name": "Hemoglobin", "test_code": "HGB", "specimen": "Whole blood (EDTA)",
     "normal_min_adult": 12.0, "normal_max_adult": 17.5,
     "normal_min_male": 13.5, "normal_max_male": 17.5, "normal_min_female": 12.0, "normal_max_female": 16.0,
     "unit": "g/dL", "critical_low": 7.0, "critical_high": 20.0, "panel": "CBC",
     "clinical_significance": "Decreased (anemia): blood loss, iron/B12/folate deficiency, chronic disease, hemolysis, bone marrow failure. "
                              "Elevated (polycythemia): dehydration, polycythemia vera, COPD, high altitude, EPO doping.",
     "interfering_factors": "Lipemia, hemolysis, methemoglobin falsely elevate. High WBC count can falsely elevate."},
    {"test_name": "Hematocrit", "test_code": "HCT", "specimen": "Whole blood (EDTA)",
     "normal_min_adult": 36.0, "normal_max_adult": 52.0,
     "normal_min_male": 41.0, "normal_max_male": 52.0, "normal_min_female": 36.0, "normal_max_female": 48.0,
     "unit": "%", "critical_low": 21.0, "critical_high": 60.0, "panel": "CBC",
     "clinical_significance": "Closely tracks hemoglobin (HCT ≈ Hgb × 3). Used for anemia assessment and blood transfusion decisions. "
                              "Target HCT in dialysis patients: 33-36%.",
     "interfering_factors": "Severe hyperglycemia can falsely lower HCT in some analyzers."},
    {"test_name": "Platelet Count", "test_code": "PLT", "specimen": "Whole blood (EDTA)",
     "normal_min_adult": 150.0, "normal_max_adult": 400.0,
     "normal_min_male": 150.0, "normal_max_male": 400.0, "normal_min_female": 150.0, "normal_max_female": 400.0,
     "unit": "x10³/µL", "critical_low": 50.0, "critical_high": 1000.0, "panel": "CBC",
     "clinical_significance": "Decreased (thrombocytopenia <150): bleeding risk, ITP, HIT, TTP, DIC, bone marrow suppression, liver disease. "
                              "Elevated (thrombocytosis >400): reactive (infection, inflammation, iron deficiency) or essential thrombocythemia.",
     "interfering_factors": "EDTA-induced platelet clumping can falsely lower count (EDTA-dependent pseudothrombocytopenia)."},
    # BMP/CMP Panel
    {"test_name": "Serum Sodium (Na+)", "test_code": "Na", "specimen": "Serum",
     "normal_min_adult": 136.0, "normal_max_adult": 145.0, "unit": "mEq/L",
     "critical_low": 120.0, "critical_high": 160.0, "panel": "BMP/CMP",
     "clinical_significance": "Hyponatremia (<136): SIADH, HF, cirrhosis, hypothyroidism, diuretics, psychogenic polydipsia. "
                              "Hypernatremia (>145): dehydration, DI (central/nephrogenic), excess sodium intake.",
     "interfering_factors": "Pseudohyponatremia with severe hyperlipidemia or hyperproteinemia (direct ISE unaffected)."},
    {"test_name": "Serum Potassium (K+)", "test_code": "K", "specimen": "Serum",
     "normal_min_adult": 3.5, "normal_max_adult": 5.0, "unit": "mEq/L",
     "critical_low": 2.5, "critical_high": 6.5, "panel": "BMP/CMP",
     "clinical_significance": "Hypokalemia (<3.5): diuretics, diarrhea, vomiting, alkalosis, hyperaldosteronism, digoxin toxicity risk. "
                              "Hyperkalemia (>5.0): renal failure, ACE inhibitors/ARBs/K-sparing diuretics, acidosis, Addison disease, rhabdomyolysis.",
     "interfering_factors": "Hemolysis (most common): releases intracellular K+, falsely elevates. Prolonged tourniquet application, fist clenching."},
    {"test_name": "Serum Creatinine", "test_code": "Cr", "specimen": "Serum",
     "normal_min_adult": 0.6, "normal_max_adult": 1.2,
     "normal_min_male": 0.7, "normal_max_male": 1.2, "normal_min_female": 0.5, "normal_max_female": 1.1,
     "unit": "mg/dL", "critical_low": None, "critical_high": 10.0, "panel": "BMP/CMP",
     "clinical_significance": "Marker of glomerular filtration rate (GFR). Elevated in acute/chronic kidney disease. "
                              "Less sensitive early marker than GFR — serum Cr doubles only when GFR halved. "
                              "Used to calculate eGFR (CKD-EPI equation). Lower in elderly, women, low muscle mass.",
     "interfering_factors": "High meat intake, creatine supplements elevate. Cimetidine, trimethoprim reduce tubular secretion, raising Cr."},
    {"test_name": "Blood Urea Nitrogen (BUN)", "test_code": "BUN", "specimen": "Serum",
     "normal_min_adult": 7.0, "normal_max_adult": 25.0, "unit": "mg/dL",
     "critical_low": None, "critical_high": 100.0, "panel": "BMP/CMP",
     "clinical_significance": "Urea is a nitrogen-containing waste product of protein catabolism. "
                              "Elevated in prerenal azotemia (dehydration), renal failure, GI bleeding, high protein diet. "
                              "BUN:Creatinine ratio >20:1 suggests prerenal; 10-20:1 suggests renal.",
     "interfering_factors": "High protein diet increases BUN. GI bleeding (blood protein absorbed) elevates BUN without affecting Cr."},
    {"test_name": "Serum Glucose (Fasting)", "test_code": "GLU-F", "specimen": "Serum/Plasma (fasting)",
     "normal_min_adult": 70.0, "normal_max_adult": 99.0, "unit": "mg/dL",
     "critical_low": 50.0, "critical_high": 500.0, "panel": "BMP/CMP",
     "clinical_significance": "Fasting glucose 70-99: Normal. 100-125 mg/dL: Impaired fasting glucose (prediabetes). "
                              "≥126 mg/dL on two occasions: Diabetes mellitus. Random ≥200 with symptoms = diabetes. "
                              "Target in T2DM: 80-130 mg/dL fasting (ADA 2024).",
     "interfering_factors": "Must be fasting 8 hours minimum. Stress, illness, steroids elevate glucose. Delay in specimen processing reduces glucose."},
    {"test_name": "Serum Calcium (Total)", "test_code": "Ca", "specimen": "Serum",
     "normal_min_adult": 8.5, "normal_max_adult": 10.5, "unit": "mg/dL",
     "critical_low": 6.5, "critical_high": 13.0, "panel": "BMP/CMP",
     "clinical_significance": "Hypocalcemia: hypoparathyroidism, vitamin D deficiency, CKD, pancreatitis, hypomagnesemia. "
                              "Symptoms: tetany, Chvostek/Trousseau signs, prolonged QT. "
                              "Hypercalcemia: primary hyperparathyroidism, malignancy (PTHrP), vitamin D toxicity, sarcoidosis.",
     "interfering_factors": "Albumin affects total calcium — correct: Ca(corrected) = Ca(measured) + 0.8 × (4.0 - albumin). "
                            "Ionized calcium is unaffected by albumin."},
    # Liver Function Tests
    {"test_name": "ALT (Alanine Aminotransferase)", "test_code": "ALT", "specimen": "Serum",
     "normal_min_adult": 7.0, "normal_max_adult": 56.0,
     "normal_min_male": 10.0, "normal_max_male": 56.0, "normal_min_female": 7.0, "normal_max_female": 45.0,
     "unit": "U/L", "critical_low": None, "critical_high": 500.0, "panel": "LFT",
     "clinical_significance": "Most specific marker for hepatocellular damage. Elevated in: hepatitis (viral, autoimmune, alcoholic), "
                              "NAFLD/NASH, drug-induced liver injury (statins, acetaminophen). "
                              "Markedly elevated (>10x ULN): acute viral hepatitis, ischemic hepatitis, acetaminophen toxicity.",
     "interfering_factors": "Intense exercise transiently elevates. Pyridoxine (B6) deficiency falsely lowers."},
    {"test_name": "AST (Aspartate Aminotransferase)", "test_code": "AST", "specimen": "Serum",
     "normal_min_adult": 10.0, "normal_max_adult": 40.0, "unit": "U/L",
     "critical_low": None, "critical_high": 500.0, "panel": "LFT",
     "clinical_significance": "Less liver-specific than ALT (also in heart, muscle, kidney). "
                              "AST:ALT ratio >2:1 suggests alcoholic hepatitis. "
                              "Elevated in MI (alongside troponin), muscle injury (rhabdomyolysis), liver disease.",
     "interfering_factors": "Hemolysis falsely elevates. Intense exercise, IM injections increase."},
    # Thyroid
    {"test_name": "TSH (Thyroid Stimulating Hormone)", "test_code": "TSH", "specimen": "Serum",
     "normal_min_adult": 0.4, "normal_max_adult": 4.0, "unit": "mIU/L",
     "critical_low": 0.01, "critical_high": 100.0, "panel": "Thyroid",
     "clinical_significance": "Best screening test for thyroid dysfunction. "
                              "Elevated (>4.0): Primary hypothyroidism (elevated TSH = pituitary trying harder). "
                              "Suppressed (<0.4): Hyperthyroidism, TSH-suppressive therapy, secondary/tertiary hypothyroidism. "
                              "Target in levothyroxine therapy: 0.5-2.0 mIU/L (general); 0.1-0.5 (thyroid cancer post-surgery).",
     "interfering_factors": "Biotin supplements (>5 mg/day) can cause falsely low TSH in immunoassays — hold biotin 2-3 days before testing."},
    # Diabetes
    {"test_name": "HbA1c (Glycated Hemoglobin)", "test_code": "HbA1c", "specimen": "Whole blood (EDTA)",
     "normal_min_adult": None, "normal_max_adult": 5.6,
     "unit": "%", "critical_low": None, "critical_high": None, "panel": "Diabetes",
     "clinical_significance": "Reflects average blood glucose over prior 2-3 months. "
                              "<5.7%: Normal. 5.7-6.4%: Prediabetes. ≥6.5%: Diabetes (diagnostic). "
                              "ADA targets: <7% (most T2DM adults); <8% (elderly, complex/comorbid). "
                              "Each 1% reduction in HbA1c reduces microvascular complications ~25-40%.",
     "interfering_factors": "Falsely low in: hemolytic anemia, sickle cell, pregnancy, recent blood transfusion, G6PD deficiency. "
                            "Falsely high in: iron deficiency anemia, vitamin B12 deficiency."},
    # Coagulation
    {"test_name": "INR (International Normalized Ratio)", "test_code": "INR", "specimen": "Citrated plasma",
     "normal_min_adult": 0.8, "normal_max_adult": 1.2, "unit": "ratio",
     "critical_low": None, "critical_high": 5.0, "panel": "Coagulation",
     "clinical_significance": "Standardized measure of extrinsic coagulation pathway (PT normalized to international reference). "
                              "Normal (1.0): No anticoagulation. "
                              "Target in AF/DVT/PE: 2.0-3.0. Mechanical mitral valve: 2.5-3.5. "
                              "Elevated (>1.2 without anticoagulation): liver disease, vitamin K deficiency, DIC, warfarin.",
     "interfering_factors": "Heparin in sample tube contamination. Incorrect sample fill volume (underfill causes falsely high result)."},
    # Cardiac Biomarkers
    {"test_name": "Troponin I (High Sensitivity)", "test_code": "hsTnI", "specimen": "Serum",
     "normal_min_adult": None, "normal_max_adult": 0.04, "unit": "ng/mL",
     "critical_low": None, "critical_high": None, "panel": "Cardiac biomarkers",
     "clinical_significance": "Gold standard biomarker for myocardial injury. Elevated in NSTEMI, STEMI, unstable angina with myocardial damage. "
                              "Rise and fall pattern is diagnostic for acute MI. "
                              "Also elevated non-ischemic causes: myocarditis, PE, HF, CKD, sepsis, cardiac procedures. "
                              "High sensitivity allows detection at 3-6 hours from symptom onset (vs 6-12h for conventional).",
     "interfering_factors": "CKD reduces troponin clearance, causing chronically elevated baseline levels. "
                            "Compare to prior baseline values."},
    # Lipid Panel
    {"test_name": "LDL Cholesterol", "test_code": "LDL-C", "specimen": "Serum (fasting preferred)",
     "normal_min_adult": None, "normal_max_adult": 130.0, "unit": "mg/dL",
     "critical_low": None, "critical_high": None, "panel": "Lipid Panel",
     "clinical_significance": "Primary target of statin therapy. Target levels by risk category: "
                              "Very high CV risk (established ASCVD): <55 mg/dL (ESC 2019) or <70 mg/dL (ACC/AHA 2018). "
                              "High risk: <70 mg/dL. Moderate risk: <100 mg/dL. Low risk: <130 mg/dL. "
                              "Each 38.7 mg/dL (1 mmol/L) reduction reduces CV events ~21%.",
     "interfering_factors": "Calculated via Friedewald equation (unreliable if TG >400 mg/dL) or directly measured. "
                            "Non-fasting specimen can reduce LDL by 3-5 mg/dL."},
    {"test_name": "HDL Cholesterol", "test_code": "HDL-C", "specimen": "Serum",
     "normal_min_adult": 40.0, "normal_max_adult": None,
     "normal_min_male": 40.0, "normal_max_male": None, "normal_min_female": 50.0, "normal_max_female": None,
     "unit": "mg/dL", "critical_low": None, "critical_high": None, "panel": "Lipid Panel",
     "clinical_significance": "Inverse risk factor for ASCVD — 'good cholesterol.' "
                              "Low HDL (<40 male, <50 female): increased CV risk, insulin resistance, metabolic syndrome. "
                              "Very high HDL (>80 mg/dL): may not be protective — evaluate for CETP deficiency.",
     "interfering_factors": "Smoking, obesity, T2DM, physical inactivity lower HDL. Exercise, moderate alcohol (1 drink/day), niacin raise HDL."},
    # eGFR
    {"test_name": "eGFR (CKD-EPI Creatinine)", "test_code": "eGFR", "specimen": "Calculated from serum creatinine",
     "normal_min_adult": 60.0, "normal_max_adult": None, "unit": "mL/min/1.73m²",
     "critical_low": 15.0, "critical_high": None, "panel": "Renal function",
     "clinical_significance": "CKD staging by eGFR: "
                              "G1 (≥90): Normal/high; G2 (60-89): Mildly decreased; "
                              "G3a (45-59): Mild-moderate decrease; G3b (30-44): Moderate-severe; "
                              "G4 (15-29): Severely decreased; G5 (<15): Kidney failure. "
                              "Used for drug dosing adjustment (metformin, gabapentin, digoxin, direct oral anticoagulants).",
     "interfering_factors": "Race correction (race-free CKD-EPI 2021 equation now standard). "
                            "Creatinine-based eGFR overestimates in low muscle mass; use cystatin C equation when uncertain."},
]

_SEED_ICD_CODES: list[dict[str, str]] = [
    {"code": "E11.9",  "description": "Type 2 diabetes mellitus without complications",
     "category": "Endocrine/Metabolic", "chapter": "Chapter 4: Endocrine, nutritional and metabolic diseases",
     "treatment_notes": "First-line: Metformin (unless contraindicated by eGFR <30). "
                        "Second-line: GLP-1 agonists (semaglutide, liraglutide) or SGLT2 inhibitors with CV benefit. "
                        "HbA1c targets: <7% most adults; <8% elderly/complex. Lifestyle: diet, exercise, weight management.",
     "related_codes": "E11.65 (with hyperglycemia), E11.40 (with diabetic neuropathy), E11.319 (with retinopathy)"},
    {"code": "E10.9",  "description": "Type 1 diabetes mellitus without complications",
     "category": "Endocrine/Metabolic", "chapter": "Chapter 4: Endocrine, nutritional and metabolic diseases",
     "treatment_notes": "Insulin therapy mandatory: basal-bolus regimen (glargine + aspart/lispro) or insulin pump. "
                        "Continuous glucose monitoring recommended. Consider adjunct: pramlintide. "
                        "HbA1c target: <7% adults; individualize in children.",
     "related_codes": "E10.65 (with hyperglycemia), E10.641 (with hypoglycemia with coma)"},
    {"code": "I10",    "description": "Essential (primary) hypertension",
     "category": "Cardiovascular", "chapter": "Chapter 9: Diseases of the circulatory system",
     "treatment_notes": "Stage 1 (130-139/80-89): Lifestyle first; add medication if high CV risk. "
                        "Stage 2 (≥140/90): Lifestyle + medications. "
                        "First-line agents: thiazides, ACE inhibitors/ARBs, CCBs, or combination. "
                        "Target: <130/80 mmHg (ACC/AHA 2018); <140/90 (JNC 8 general population).",
     "related_codes": "I11 (hypertensive heart disease), I12 (hypertensive CKD), I13 (hypertensive heart and CKD)"},
    {"code": "I50.20", "description": "Unspecified systolic (congestive) heart failure",
     "category": "Cardiovascular", "chapter": "Chapter 9: Diseases of the circulatory system",
     "treatment_notes": "HFrEF (EF<40%): ACE inhibitor/ARB or ARNI (sacubitril/valsartan), "
                        "beta-blocker (carvedilol, metoprolol succinate, bisoprolol), MRA (spironolactone), "
                        "SGLT2 inhibitor (dapagliflozin/empagliflozin). Loop diuretic for congestion. "
                        "ICD and CRT-D for eligible patients (EF≤35%, LBBB).",
     "related_codes": "I50.9 (unspecified HF), I50.30 (unspecified diastolic HF), I50.1 (left ventricular failure)"},
    {"code": "I50.9",  "description": "Heart failure, unspecified",
     "category": "Cardiovascular", "chapter": "Chapter 9: Diseases of the circulatory system",
     "treatment_notes": "Echocardiography required to classify EF and guide therapy. "
                        "Treat underlying cause: ischemia (revascularization), AF (rate/rhythm control), HTN (BP control). "
                        "Fluid restriction 1.5-2 L/day for congested patients. Daily weight monitoring.",
     "related_codes": "I50.20 (systolic HF), I50.30 (diastolic HF), I50.1 (left ventricular failure)"},
    {"code": "I25.10", "description": "Atherosclerotic heart disease of native coronary artery without angina pectoris",
     "category": "Cardiovascular", "chapter": "Chapter 9: Diseases of the circulatory system",
     "treatment_notes": "Secondary prevention: high-intensity statin (atorvastatin 40-80 mg), aspirin 75-100 mg, "
                        "ACE inhibitor, beta-blocker (if prior MI or HFrEF), PCSK9 inhibitor if LDL >70 on max statin. "
                        "Lifestyle: smoking cessation, cardiac rehab, diet, exercise.",
     "related_codes": "I25.110 (with unstable angina), I25.700 (with CABG, native coronary)"},
    {"code": "I48.91", "description": "Unspecified atrial fibrillation",
     "category": "Cardiovascular", "chapter": "Chapter 9: Diseases of the circulatory system",
     "treatment_notes": "Rate control: beta-blocker or non-dihydropyridine CCB (verapamil, diltiazem) — target HR <80 at rest. "
                        "Anticoagulation: all AF with CHA₂DS₂-VASc score ≥2 (male) or ≥3 (female) — prefer DOAC over warfarin. "
                        "Rhythm control: antiarrhythmic drugs (amiodarone, flecainide) or catheter ablation.",
     "related_codes": "I48.0 (paroxysmal AF), I48.11 (longstanding persistent AF), I48.20 (chronic AF)"},
    {"code": "N18.3",  "description": "Chronic kidney disease, stage 3",
     "category": "Renal/Urological", "chapter": "Chapter 14: Diseases of the genitourinary system",
     "treatment_notes": "eGFR 30-59 mL/min/1.73m². KDIGO goals: BP <130/80, ACE inhibitor/ARB for proteinuric CKD. "
                        "Avoid nephrotoxins (NSAIDs, aminoglycosides, iodinated contrast without precaution). "
                        "Adjust renally-cleared medications. Monitor: eGFR, K+, Hgb, PTH, phosphorus, bicarbonate.",
     "related_codes": "N18.31 (CKD3a, eGFR 45-59), N18.32 (CKD3b, eGFR 30-44), N18.4 (CKD stage 4)"},
    {"code": "N18.4",  "description": "Chronic kidney disease, stage 4",
     "category": "Renal/Urological", "chapter": "Chapter 14: Diseases of the genitourinary system",
     "treatment_notes": "eGFR 15-29 mL/min/1.73m². Refer to nephrology urgently. Prepare for renal replacement therapy. "
                        "Contraindicate metformin, NSAIDs, many antibiotics and contrast without specific precautions. "
                        "Treat anemia (ESA + IV iron), metabolic acidosis (bicarbonate supplementation), "
                        "secondary hyperparathyroidism (phosphate binders, calcitriol/cinacalcet).",
     "related_codes": "N18.3 (CKD3), N18.5 (CKD5), N18.6 (ESRD), Z99.2 (dialysis dependence)"},
    {"code": "J44.1",  "description": "Chronic obstructive pulmonary disease with (acute) exacerbation",
     "category": "Respiratory", "chapter": "Chapter 10: Diseases of the respiratory system",
     "treatment_notes": "Acute exacerbation treatment: short-acting bronchodilators (SABA + SAMA), systemic corticosteroids "
                        "(prednisolone 40 mg x 5 days), antibiotics if purulent sputum or increased dyspnea/sputum "
                        "(amoxicillin-clavulanate, azithromycin). Supplemental O2 target SpO2 88-92%. "
                        "Stable COPD maintenance: LAMA ± LABA ± ICS based on GOLD group.",
     "related_codes": "J44.0 (COPD with acute lower respiratory infection), J44.9 (COPD unspecified)"},
    {"code": "E78.5",  "description": "Hyperlipidemia, unspecified",
     "category": "Endocrine/Metabolic", "chapter": "Chapter 4: Endocrine, nutritional and metabolic diseases",
     "treatment_notes": "Calculate 10-year ASCVD risk (pooled cohort equations). "
                        "Very high risk (ASCVD present): atorvastatin 40-80 mg target LDL <70 mg/dL. "
                        "High risk (10-year risk ≥7.5%): moderate-to-high intensity statin. "
                        "Lifestyle: Mediterranean diet, 150 min/week aerobic exercise, weight management, smoking cessation.",
     "related_codes": "E78.00 (pure hypercholesterolemia), E78.1 (pure hypertriglyceridemia), E78.2 (mixed hyperlipidemia)"},
    {"code": "K21.0",  "description": "Gastro-oesophageal reflux disease with oesophagitis",
     "category": "Gastrointestinal", "chapter": "Chapter 11: Diseases of the digestive system",
     "treatment_notes": "Step-up therapy: lifestyle changes → antacids/H2 blockers → PPI (omeprazole 20-40 mg daily). "
                        "Erosive esophagitis: 8 weeks PPI, then reassess. "
                        "Avoid: spicy/fatty foods, caffeine, alcohol, late meals, tobacco, NSAIDs. "
                        "Elevate head of bed 15-20 cm. H. pylori testing and eradication if positive.",
     "related_codes": "K21.9 (GERD without esophagitis), K22.10 (Barrett esophagus without dysplasia)"},
    {"code": "M54.5",  "description": "Low back pain",
     "category": "Musculoskeletal", "chapter": "Chapter 13: Diseases of the musculoskeletal system",
     "treatment_notes": "First-line: NSAIDs (ibuprofen, naproxen) with PPI protection, topical NSAIDs. "
                        "Non-pharmacologic (preferred for chronic): physical therapy, exercise, CBT, yoga, acupuncture. "
                        "Avoid bed rest. Opioids: last resort for short-term severe acute pain only. "
                        "Red flags requiring imaging: age>50, trauma, cancer history, fever, bowel/bladder dysfunction.",
     "related_codes": "M54.50 (nonspecific LBP), M51.16 (intervertebral disc degeneration), M47.816 (spondylosis with radiculopathy)"},
    {"code": "F32.1",  "description": "Major depressive disorder, single episode, moderate",
     "category": "Mental Health", "chapter": "Chapter 5: Mental and behavioural disorders",
     "treatment_notes": "First-line: SSRIs (sertraline 50-200 mg, escitalopram 10-20 mg). "
                        "Second-line: SNRIs (venlafaxine, duloxetine), bupropion, mirtazapine. "
                        "Psychotherapy: CBT equivalent to antidepressants for mild-moderate; combination preferred for severe. "
                        "Assess suicide risk at each visit. Adequate trial: 4-8 weeks at therapeutic dose.",
     "related_codes": "F32.0 (mild MDD), F32.2 (severe without psychosis), F33.1 (recurrent moderate MDD)"},
    {"code": "J06.9",  "description": "Acute upper respiratory infection, unspecified",
     "category": "Respiratory", "chapter": "Chapter 10: Diseases of the respiratory system",
     "treatment_notes": "Common cold (viral in >90%): supportive care only. "
                        "Analgesics (acetaminophen, ibuprofen) for fever/pain. Decongestants (pseudoephedrine) for congestion. "
                        "Zinc lozenges may shorten duration. "
                        "Antibiotics NOT indicated for viral URI. Avoid unnecessary antibiotics — antimicrobial resistance.",
     "related_codes": "J00 (acute nasopharyngitis), J02.9 (acute pharyngitis, unspecified), J20.9 (acute bronchitis)"},
    {"code": "D64.9",  "description": "Anaemia, unspecified",
     "category": "Hematological", "chapter": "Chapter 3: Diseases of the blood and blood-forming organs",
     "treatment_notes": "Workup: CBC with differential, reticulocyte count, iron studies, B12, folate, peripheral smear. "
                        "Iron deficiency: oral iron (ferrous sulfate 325 mg TID) or IV iron (ferric carboxymaltose) if malabsorption/intolerance. "
                        "B12 deficiency: IM cyanocobalamin 1000 mcg daily x7, then weekly x4, then monthly. "
                        "Treat underlying cause. Transfusion if Hgb <7 (or <8 with cardiac disease).",
     "related_codes": "D50.9 (iron deficiency anemia), D51.0 (vitamin B12 deficiency anemia), D53.9 (nutritional anemia)"},
    {"code": "E11.65", "description": "Type 2 diabetes mellitus with hyperglycemia",
     "category": "Endocrine/Metabolic", "chapter": "Chapter 4: Endocrine, nutritional and metabolic diseases",
     "treatment_notes": "Identify and treat precipitating cause (infection, medication nonadherence, dietary indiscretion). "
                        "Fasting glucose >250-300 mg/dL without ketosis: adjust outpatient medications. "
                        "Glucose >400 mg/dL or symptoms of dehydration: IV fluids, IV insulin protocol. "
                        "Review and optimize antidiabetic regimen after acute episode resolves.",
     "related_codes": "E11.9 (T2DM without complications), E11.649 (T2DM with hypoglycemia)"},
    {"code": "Z87.891", "description": "Personal history of nicotine dependence",
     "category": "Health Status", "chapter": "Chapter 21: Factors influencing health status and contact with health services",
     "treatment_notes": "Cessation support: Combination NRT (patch + gum/lozenge) or varenicline (Chantix, first-line), "
                        "or bupropion. Behavioral counseling doubles cessation rates. "
                        "Advise against e-cigarettes/vaping for cessation — insufficient evidence. "
                        "5A's counseling: Ask, Advise, Assess, Assist, Arrange. Follow up at 1-2 weeks.",
     "related_codes": "F17.210 (nicotine dependence, cigarettes, uncomplicated), Z72.0 (tobacco use)"},
    {"code": "E66.01", "description": "Morbid (severe) obesity due to excess calories",
     "category": "Endocrine/Metabolic", "chapter": "Chapter 4: Endocrine, nutritional and metabolic diseases",
     "treatment_notes": "BMI ≥40 (or ≥35 with comorbidities). Comprehensive management: "
                        "Lifestyle (caloric restriction + 150 min/week exercise), pharmacotherapy "
                        "(semaglutide 2.4 mg/week SC, tirzepatide, orlistat, phentermine-topiramate), "
                        "or bariatric surgery (sleeve gastrectomy, Roux-en-Y gastric bypass) for BMI ≥40 or ≥35 with comorbidities.",
     "related_codes": "E66.09 (other obesity due to excess calories), E66.9 (obesity, unspecified), Z68 (BMI codes)"},
    {"code": "I21.9",  "description": "Acute myocardial infarction, unspecified",
     "category": "Cardiovascular", "chapter": "Chapter 9: Diseases of the circulatory system",
     "treatment_notes": "STEMI: Primary PCI within 90 min of first medical contact (door-to-balloon <90 min). "
                        "NSTEMI: Dual antiplatelet (aspirin 162-325 mg + P2Y12 inhibitor), anticoagulation, "
                        "high-intensity statin, early invasive strategy within 24-72h. "
                        "Post-MI medications: aspirin, P2Y12 inhibitor (12 months), beta-blocker, ACE inhibitor, statin.",
     "related_codes": "I21.01 (STEMI anterior wall), I21.19 (STEMI other site), I21.4 (NSTEMI)"},
    {"code": "J18.9",  "description": "Pneumonia, unspecified organism",
     "category": "Respiratory", "chapter": "Chapter 10: Diseases of the respiratory system",
     "treatment_notes": "Assess severity with CURB-65 score (Confusion, Urea >7, RR ≥30, BP <90/60, Age ≥65). "
                        "CAP outpatient (no comorbidities): amoxicillin 1g TID or doxycycline 100mg BD. "
                        "CAP outpatient (with comorbidities): respiratory fluoroquinolone or beta-lactam + macrolide. "
                        "Inpatient: beta-lactam + macrolide or respiratory fluoroquinolone. "
                        "Duration: 5 days minimum; extend to 7 days if MRSA/Pseudomonas suspected.",
     "related_codes": "J15.9 (bacterial pneumonia, unspecified), J12.9 (viral pneumonia, unspecified)"},
]


# ===========================================================================
# SQLITE TOOL CLASS
# ===========================================================================

class SQLiteTool:
    """
    Medical knowledge retrieval tool backed by a local SQLite database.

    Provides structured retrieval for:
    - Drug information (mechanism, dosing, contraindications, warnings)
    - Drug-drug interactions (severity, mechanism, management)
    - Laboratory reference ranges (normal values, critical thresholds)
    - ICD-10 diagnosis codes (descriptions, treatment notes)

    Public interface:
        tool = SQLiteTool()
        result = tool.query("warfarin aspirin interaction")
        # Returns: ToolResult with EvidenceItem list

    The executor calls tool.query() and receives a ToolResult.
    """

    def __init__(self) -> None:
        self._config = get_config()
        self._db_path: Path = self._config.sqlite.db_path
        self._max_results: int = self._config.sqlite.max_results
        self._initialized: bool = False

        # Ensure parent directories exist
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "SQLiteTool: initializing database at {}",
            self._db_path,
        )
        self._initialize_database()

    # -----------------------------------------------------------------------
    # CONNECTION MANAGEMENT
    # -----------------------------------------------------------------------

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Context manager for SQLite connections.

        Opens a fresh connection for each query (thread-safe for Streamlit),
        enables WAL mode for concurrent reads, and enforces foreign key constraints.
        Always closes the connection even if an exception is raised.
        """
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                str(self._db_path),
                timeout=self._config.sqlite.timeout_seconds,
                check_same_thread=self._config.sqlite.check_same_thread,
                detect_types=sqlite3.PARSE_DECLTYPES,
            )
            conn.row_factory = sqlite3.Row      # Access columns by name
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA cache_size=2000")
            yield conn
        except sqlite3.Error as exc:
            logger.error("SQLiteTool: connection error: {}", exc)
            raise
        finally:
            if conn:
                conn.close()

    # -----------------------------------------------------------------------
    # DATABASE INITIALIZATION
    # -----------------------------------------------------------------------

    def _initialize_database(self) -> None:
        """
        Create tables if they don't exist and seed them if empty.
        Called once in __init__. Idempotent — safe to run multiple times.
        """
        try:
            with self._get_connection() as conn:
                # Create tables
                for ddl in [_DDL_DRUGS, _DDL_INTERACTIONS, _DDL_LAB_REFERENCE, _DDL_ICD_CODES]:
                    conn.executescript(ddl)
                conn.commit()

            # Seed data only if tables are empty
            self._seed_if_empty()
            self._initialized = True
            logger.info("SQLiteTool: database initialized successfully at {}", self._db_path)

        except Exception as exc:
            logger.error("SQLiteTool: initialization failed: {}", exc)
            raise

    def _seed_if_empty(self) -> None:
        """
        Seed all tables with production clinical reference data.
        Only runs if the table is empty (idempotent).
        """
        with self._get_connection() as conn:
            # Seed drugs
            drug_count = conn.execute("SELECT COUNT(*) FROM drugs").fetchone()[0]
            if drug_count == 0:
                self._seed_drugs(conn)
                logger.info("SQLiteTool: seeded {} drugs", len(_SEED_DRUGS))

            # Seed interactions
            int_count = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
            if int_count == 0:
                self._seed_interactions(conn)
                logger.info("SQLiteTool: seeded {} interactions", len(_SEED_INTERACTIONS))

            # Seed lab reference
            lab_count = conn.execute("SELECT COUNT(*) FROM lab_reference").fetchone()[0]
            if lab_count == 0:
                self._seed_lab_reference(conn)
                logger.info("SQLiteTool: seeded {} lab tests", len(_SEED_LAB_REFERENCE))

            # Seed ICD codes
            icd_count = conn.execute("SELECT COUNT(*) FROM icd_codes").fetchone()[0]
            if icd_count == 0:
                self._seed_icd_codes(conn)
                logger.info("SQLiteTool: seeded {} ICD codes", len(_SEED_ICD_CODES))

            conn.commit()

    def _seed_drugs(self, conn: sqlite3.Connection) -> None:
        fields = [
            "name", "generic_name", "brand_names", "drug_class", "mechanism",
            "indications", "dosage_adult", "dosage_renal", "dosage_hepatic",
            "contraindications", "side_effects", "warnings",
            "pregnancy_category", "monitoring",
        ]
        placeholders = ", ".join("?" for _ in fields)
        sql = f"INSERT INTO drugs ({', '.join(fields)}) VALUES ({placeholders})"
        conn.executemany(sql, [tuple(d.get(f, "") for f in fields) for d in _SEED_DRUGS])

    def _seed_interactions(self, conn: sqlite3.Connection) -> None:
        fields = ["drug_a", "drug_b", "severity", "mechanism", "clinical_effect", "management"]
        placeholders = ", ".join("?" for _ in fields)
        sql = f"INSERT INTO interactions ({', '.join(fields)}) VALUES ({placeholders})"
        conn.executemany(sql, [tuple(d.get(f, "") for f in fields) for d in _SEED_INTERACTIONS])

    def _seed_lab_reference(self, conn: sqlite3.Connection) -> None:
        fields = [
            "test_name", "test_code", "specimen", "normal_min_adult", "normal_max_adult",
            "normal_min_male", "normal_max_male", "normal_min_female", "normal_max_female",
            "unit", "critical_low", "critical_high", "clinical_significance",
            "interfering_factors", "panel",
        ]
        placeholders = ", ".join("?" for _ in fields)
        sql = f"INSERT INTO lab_reference ({', '.join(fields)}) VALUES ({placeholders})"
        conn.executemany(sql, [tuple(d.get(f) for f in fields) for d in _SEED_LAB_REFERENCE])

    def _seed_icd_codes(self, conn: sqlite3.Connection) -> None:
        fields = ["code", "description", "category", "chapter", "treatment_notes", "related_codes"]
        placeholders = ", ".join("?" for _ in fields)
        sql = f"INSERT INTO icd_codes ({', '.join(fields)}) VALUES ({placeholders})"
        conn.executemany(sql, [tuple(d.get(f, "") for f in fields) for d in _SEED_ICD_CODES])

    # -----------------------------------------------------------------------
    # QUERY INTENT DETECTION
    # -----------------------------------------------------------------------

    _INTERACTION_KEYWORDS: frozenset[str] = frozenset([
        "interact", "interaction", "interactions", "combined with", "taken with",
        "together", "concurrent", "concomitant", "mixing", "combination of",
    ])

    _LAB_KEYWORDS: frozenset[str] = frozenset([
        "lab", "laboratory", "test", "range", "normal", "reference", "level",
        "blood test", "serum", "plasma", "panel", "cbc", "bmp", "cmp", "lft",
        "sodium", "potassium", "creatinine", "glucose", "hemoglobin", "hematocrit",
        "platelet", "wbc", "rbc", "alt", "ast", "tsh", "hba1c", "inr", "troponin",
        "ldl", "hdl", "cholesterol", "triglyceride", "egfr", "bun",
    ])

    _ICD_KEYWORDS: frozenset[str] = frozenset([
        "icd", "icd-10", "icd10", "diagnosis code", "code for", "billing",
        "classification",
    ])

    _DRUG_KEYWORDS: frozenset[str] = frozenset([
        "drug", "medication", "medicine", "dose", "dosing", "dosage", "mechanism",
        "indication", "contraindication", "side effect", "warning", "adverse",
        "tablet", "capsule", "pill", "mg", "mcg", "units",
    ])

    def _detect_query_intents(self, query: str) -> list[str]:
        """
        Determine which table(s) to query based on query keywords.

        Returns a list of intent strings: 'interaction', 'lab', 'icd', 'drug'.
        Multiple intents can be detected for compound queries.
        """
        q = query.lower()
        intents: list[str] = []

        if any(kw in q for kw in self._INTERACTION_KEYWORDS):
            intents.append("interaction")
        if any(kw in q for kw in self._LAB_KEYWORDS):
            intents.append("lab")
        if any(kw in q for kw in self._ICD_KEYWORDS):
            intents.append("icd")
        if any(kw in q for kw in self._DRUG_KEYWORDS) and "interaction" not in intents:
            intents.append("drug")

        # Default to drug + lab if no specific intent detected
        if not intents:
            intents = ["drug", "lab", "icd"]

        return intents

    def _extract_drug_names(self, query: str) -> list[str]:
        """
        Extract candidate drug names from the query by matching against
        the known drugs list. Returns up to 5 matches.
        """
        q_lower = query.lower()
        known_drugs = [
            "metformin", "warfarin", "aspirin", "insulin", "lisinopril",
            "atorvastatin", "amiodarone", "digoxin", "furosemide", "clopidogrel",
            "omeprazole", "levothyroxine", "amlodipine", "ibuprofen",
            "acetaminophen", "paracetamol", "codeine", "morphine", "prednisone",
            "prednisolone", "metoprolol", "carvedilol", "bisoprolol",
            "verapamil", "diltiazem", "losartan", "valsartan",
        ]
        return [drug for drug in known_drugs if drug in q_lower][:5]

    # -----------------------------------------------------------------------
    # TABLE-SPECIFIC QUERY METHODS
    # -----------------------------------------------------------------------

    def _query_interactions(
        self,
        query: str,
        drug_names: list[str],
    ) -> list[sqlite3.Row]:
        """Search the interactions table for matching drug pairs."""
        with self._get_connection() as conn:
            if drug_names:
                # Build an OR clause matching either drug_a or drug_b
                conditions = []
                params: list[str] = []
                for drug in drug_names:
                    conditions.append("(LOWER(drug_a) LIKE ? OR LOWER(drug_b) LIKE ?)")
                    params.extend([f"%{drug}%", f"%{drug}%"])

                sql = f"""
                    SELECT * FROM interactions
                    WHERE {" OR ".join(conditions)}
                    ORDER BY CASE severity
                        WHEN 'contraindicated' THEN 1
                        WHEN 'major' THEN 2
                        WHEN 'moderate' THEN 3
                        WHEN 'minor' THEN 4
                        ELSE 5
                    END
                    LIMIT ?
                """
                params.append(str(self._max_results))
                return conn.execute(sql, params).fetchall()
            else:
                # Fallback: full-text search on clinical_effect and mechanism
                terms = [t for t in query.lower().split() if len(t) > 3][:5]
                if not terms:
                    return []
                conditions = " OR ".join(
                    "LOWER(clinical_effect) LIKE ? OR LOWER(mechanism) LIKE ?" for _ in terms
                )
                params_fb = [item for t in terms for item in (f"%{t}%", f"%{t}%")]
                sql = f"""
                    SELECT * FROM interactions
                    WHERE {conditions}
                    ORDER BY CASE severity WHEN 'major' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END
                    LIMIT ?
                """
                params_fb.append(self._max_results)
                return conn.execute(sql, params_fb).fetchall()

    def _query_drugs(self, query: str, drug_names: list[str]) -> list[sqlite3.Row]:
        """Search the drugs table for matching drug names or classes."""
        with self._get_connection() as conn:
            if drug_names:
                conditions = " OR ".join(
                    "LOWER(name) LIKE ? OR LOWER(generic_name) LIKE ? OR LOWER(brand_names) LIKE ?"
                    for _ in drug_names
                )
                params = [item for d in drug_names for item in (f"%{d}%", f"%{d}%", f"%{d}%")]
                sql = f"""
                    SELECT * FROM drugs
                    WHERE {conditions}
                    ORDER BY name
                    LIMIT ?
                """
                params.append(self._max_results)
                return conn.execute(sql, params).fetchall()
            else:
                # Keyword search across drug_class and indications
                terms = [t for t in query.lower().split() if len(t) > 4][:4]
                if not terms:
                    return []
                conditions = " OR ".join(
                    "LOWER(drug_class) LIKE ? OR LOWER(indications) LIKE ? OR LOWER(name) LIKE ?"
                    for _ in terms
                )
                params_fb = [item for t in terms for item in (f"%{t}%", f"%{t}%", f"%{t}%")]
                sql = f"SELECT * FROM drugs WHERE {conditions} ORDER BY name LIMIT ?"
                params_fb.append(self._max_results)
                return conn.execute(sql, params_fb).fetchall()

    def _query_lab_reference(self, query: str) -> list[sqlite3.Row]:
        """Search the lab_reference table for matching test names."""
        q_lower = query.lower()
        with self._get_connection() as conn:
            # Extract meaningful terms (avoid stop words)
            stop_words = {"normal", "range", "level", "for", "what", "the", "is", "are", "test"}
            terms = [
                t for t in re.split(r'\W+', q_lower)
                if len(t) > 2 and t not in stop_words
            ][:6]

            if not terms:
                return conn.execute("SELECT * FROM lab_reference LIMIT ?", [self._max_results]).fetchall()

            conditions = " OR ".join(
                "LOWER(test_name) LIKE ? OR LOWER(test_code) LIKE ? OR LOWER(panel) LIKE ?"
                for _ in terms
            )
            params = [item for t in terms for item in (f"%{t}%", f"%{t}%", f"%{t}%")]
            sql = f"SELECT * FROM lab_reference WHERE {conditions} ORDER BY test_name LIMIT ?"
            params.append(self._max_results)
            return conn.execute(sql, params).fetchall()

    def _query_icd_codes(self, query: str) -> list[sqlite3.Row]:
        """Search the icd_codes table by code or description."""
        q_lower = query.lower().strip()
        with self._get_connection() as conn:
            # First: try direct ICD code match (e.g. "E11.9", "I10")
            code_match = re.search(r'\b([A-Z]\d{2}\.?\d*)\b', query, re.IGNORECASE)
            if code_match:
                code = code_match.group(1).upper()
                rows = conn.execute(
                    "SELECT * FROM icd_codes WHERE UPPER(code) LIKE ? LIMIT ?",
                    [f"%{code}%", self._max_results],
                ).fetchall()
                if rows:
                    return rows

            # Fallback: keyword search on description, category, treatment_notes
            stop_words = {"code", "icd", "diagnosis", "for", "what", "the", "is"}
            terms = [
                t for t in re.split(r'\W+', q_lower)
                if len(t) > 3 and t not in stop_words
            ][:5]

            if not terms:
                return conn.execute("SELECT * FROM icd_codes LIMIT ?", [self._max_results]).fetchall()

            conditions = " OR ".join(
                "LOWER(description) LIKE ? OR LOWER(category) LIKE ? OR LOWER(treatment_notes) LIKE ?"
                for _ in terms
            )
            params = [item for t in terms for item in (f"%{t}%", f"%{t}%", f"%{t}%")]
            sql = f"SELECT * FROM icd_codes WHERE {conditions} ORDER BY code LIMIT ?"
            params.append(self._max_results)
            return conn.execute(sql, params).fetchall()

    # -----------------------------------------------------------------------
    # EVIDENCE ITEM CONVERTERS
    # -----------------------------------------------------------------------

    def _drug_row_to_evidence(self, row: sqlite3.Row, query: str) -> EvidenceItem:
        """Convert a drugs table row to an EvidenceItem."""
        content_parts = [
            f"DRUG: {row['name']} ({row['generic_name']})",
            f"Brand Names: {row['brand_names']}",
            f"Drug Class: {row['drug_class']}",
            f"Mechanism: {row['mechanism']}",
            f"Indications: {row['indications']}",
            f"Adult Dosage: {row['dosage_adult']}",
        ]
        if row["dosage_renal"]:
            content_parts.append(f"Renal Dosing: {row['dosage_renal']}")
        if row["dosage_hepatic"]:
            content_parts.append(f"Hepatic Dosing: {row['dosage_hepatic']}")
        if row["contraindications"]:
            content_parts.append(f"Contraindications: {row['contraindications']}")
        if row["side_effects"]:
            content_parts.append(f"Side Effects: {row['side_effects']}")
        if row["warnings"]:
            content_parts.append(f"Warnings: {row['warnings']}")
        if row["monitoring"]:
            content_parts.append(f"Monitoring Parameters: {row['monitoring']}")

        content = "\n".join(content_parts)
        relevance = self._compute_relevance(query, content)

        return EvidenceItem(
            content=content,
            source=f"MediGuard Drug Database — {row['name']}",
            tool_name=ToolName.SQLITE,
            relevance_score=relevance,
            chunk_id=f"drug_{row['id']}",
            metadata={
                "table": "drugs",
                "drug_name": row["name"],
                "drug_class": row["drug_class"],
                "pregnancy_category": row["pregnancy_category"],
            },
        )

    def _interaction_row_to_evidence(self, row: sqlite3.Row, query: str) -> EvidenceItem:
        """Convert an interactions table row to an EvidenceItem."""
        severity_emoji = {
            "contraindicated": "🚫",
            "major":    "⚠️ MAJOR",
            "moderate": "⚡ MODERATE",
            "minor":    "ℹ️ MINOR",
        }.get(row["severity"], row["severity"].upper())

        content = (
            f"DRUG INTERACTION: {row['drug_a']} ↔ {row['drug_b']}\n"
            f"Severity: {severity_emoji}\n"
            f"Mechanism: {row['mechanism']}\n"
            f"Clinical Effect: {row['clinical_effect']}\n"
            f"Clinical Management: {row['management']}\n"
            f"Evidence Level: {row['evidence_level']}"
        )
        relevance = self._compute_relevance(query, content)

        # Major/contraindicated interactions get a relevance boost
        severity_boost = {"contraindicated": 0.15, "major": 0.10, "moderate": 0.05, "minor": 0.0}
        boosted = min(1.0, relevance + severity_boost.get(row["severity"], 0.0))

        return EvidenceItem(
            content=content,
            source=f"MediGuard Drug Interaction Database — {row['drug_a']} / {row['drug_b']}",
            tool_name=ToolName.SQLITE,
            relevance_score=boosted,
            chunk_id=f"interaction_{row['id']}",
            metadata={
                "table":    "interactions",
                "drug_a":   row["drug_a"],
                "drug_b":   row["drug_b"],
                "severity": row["severity"],
            },
        )

    def _lab_row_to_evidence(self, row: sqlite3.Row, query: str) -> EvidenceItem:
        """Convert a lab_reference table row to an EvidenceItem."""
        # Build reference range string
        if row["normal_min_male"] and row["normal_min_female"]:
            ref_range = (
                f"Male: {row['normal_min_male']} – {row['normal_max_male']} {row['unit']}, "
                f"Female: {row['normal_min_female']} – {row['normal_max_female']} {row['unit']}"
            )
        elif row["normal_min_adult"] is not None:
            ref_range = f"{row['normal_min_adult']} – {row['normal_max_adult']} {row['unit']}"
        else:
            ref_range = f"Upper limit: {row['normal_max_adult']} {row['unit']}"

        # Critical values
        critical_parts = []
        if row["critical_low"] is not None:
            critical_parts.append(f"Critical Low: <{row['critical_low']} {row['unit']}")
        if row["critical_high"] is not None:
            critical_parts.append(f"Critical High: >{row['critical_high']} {row['unit']}")
        critical_str = " | ".join(critical_parts) if critical_parts else "Not defined"

        content = (
            f"LAB TEST: {row['test_name']} ({row['test_code'] or 'N/A'})\n"
            f"Panel: {row['panel'] or 'General'}\n"
            f"Specimen: {row['specimen']}\n"
            f"Normal Reference Range: {ref_range}\n"
            f"Critical Values: {critical_str}\n"
            f"Clinical Significance: {row['clinical_significance']}\n"
            f"Interfering Factors: {row['interfering_factors'] or 'None documented'}"
        )
        relevance = self._compute_relevance(query, content)

        return EvidenceItem(
            content=content,
            source=f"MediGuard Lab Reference Database — {row['test_name']}",
            tool_name=ToolName.SQLITE,
            relevance_score=relevance,
            chunk_id=f"lab_{row['id']}",
            metadata={
                "table":     "lab_reference",
                "test_name": row["test_name"],
                "test_code": row["test_code"],
                "panel":     row["panel"],
                "unit":      row["unit"],
            },
        )

    def _icd_row_to_evidence(self, row: sqlite3.Row, query: str) -> EvidenceItem:
        """Convert an icd_codes table row to an EvidenceItem."""
        content = (
            f"ICD-10 CODE: {row['code']}\n"
            f"Description: {row['description']}\n"
            f"Category: {row['category']}\n"
            f"Chapter: {row['chapter']}\n"
            f"Treatment Notes: {row['treatment_notes']}\n"
            f"Related Codes: {row['related_codes'] or 'See ICD-10 manual'}"
        )
        relevance = self._compute_relevance(query, content)

        return EvidenceItem(
            content=content,
            source=f"MediGuard ICD-10 Database — {row['code']}",
            tool_name=ToolName.SQLITE,
            relevance_score=relevance,
            chunk_id=f"icd_{row['id']}",
            metadata={
                "table":       "icd_codes",
                "icd_code":    row["code"],
                "description": row["description"],
                "category":    row["category"],
            },
        )

    # -----------------------------------------------------------------------
    # RELEVANCE SCORING
    # -----------------------------------------------------------------------

    def _compute_relevance(self, query: str, content: str) -> float:
        """
        Compute a keyword-overlap relevance score between query and content.

        Uses normalized term frequency — fraction of unique query terms
        found in content. This is a fast, lightweight alternative to
        cosine similarity for structured database results.

        Returns a float in [0.30, 0.98] — SQLite results always have
        some relevance since they were query-matched; 0.30 floor prevents
        them from being filtered out by score threshold.
        """
        query_terms = set(re.split(r'\W+', query.lower())) - {"the", "a", "an", "is", "are", "for", "of", "in", "with"}
        query_terms = {t for t in query_terms if len(t) > 2}
        if not query_terms:
            return 0.60

        content_lower = content.lower()
        matched = sum(1 for term in query_terms if term in content_lower)
        raw_score = matched / len(query_terms)

        # Scale from [0.30, 0.98] — SQLite results are structurally relevant
        return round(0.30 + raw_score * 0.68, 4)

    # -----------------------------------------------------------------------
    # MAIN PUBLIC INTERFACE
    # -----------------------------------------------------------------------

    def query(self, query: str) -> ToolResult:
        """
        Execute a medical knowledge query against the SQLite database.

        This is the primary entry point called by the executor. It:
        1. Detects query intent (interaction / drug / lab / ICD)
        2. Routes to appropriate table query method(s)
        3. Converts rows to EvidenceItem objects
        4. Returns a ToolResult with all evidence ranked by relevance

        Args:
            query: The (rewritten) medical query string from the router.

        Returns:
            ToolResult: Contains evidence_items, success flag, and latency.
        """
        start_time = time.perf_counter()
        logger.info("SQLiteTool: executing query: {!r}", query[:80])

        evidence_items: list[EvidenceItem] = []

        try:
            intents = self._detect_query_intents(query)
            drug_names = self._extract_drug_names(query)

            logger.debug(
                "SQLiteTool: detected intents={}, drug_names={}",
                intents, drug_names,
            )

            # Route to appropriate query methods
            if "interaction" in intents:
                rows = self._query_interactions(query, drug_names)
                evidence_items.extend(
                    self._interaction_row_to_evidence(row, query) for row in rows
                )

            if "drug" in intents:
                rows = self._query_drugs(query, drug_names)
                evidence_items.extend(
                    self._drug_row_to_evidence(row, query) for row in rows
                )

            if "lab" in intents:
                rows = self._query_lab_reference(query)
                evidence_items.extend(
                    self._lab_row_to_evidence(row, query) for row in rows
                )

            if "icd" in intents:
                rows = self._query_icd_codes(query)
                evidence_items.extend(
                    self._icd_row_to_evidence(row, query) for row in rows
                )

            # Sort by relevance score, descending; cap at max_results
            evidence_items.sort(key=lambda x: x.relevance_score, reverse=True)
            evidence_items = evidence_items[: self._max_results]

            latency_ms = (time.perf_counter() - start_time) * 1000

            logger.info(
                "SQLiteTool: retrieved {} evidence items in {:.1f}ms (intents={})",
                len(evidence_items),
                latency_ms,
                intents,
            )

            return ToolResult(
                tool_name=ToolName.SQLITE,
                success=True,
                evidence_items=evidence_items,
                latency_ms=latency_ms,
                query_used=query,
                raw_count=len(evidence_items),
                metadata={
                    "intents":    intents,
                    "drug_names": drug_names,
                    "db_path":    str(self._db_path),
                },
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000
            logger.error("SQLiteTool: query failed: {} — query: {!r}", exc, query[:80])
            return ToolResult(
                tool_name=ToolName.SQLITE,
                success=False,
                evidence_items=[],
                error_message=str(exc),
                error_type=type(exc).__name__,
                latency_ms=latency_ms,
                query_used=query,
            )

    # -----------------------------------------------------------------------
    # UTILITY / ADMIN METHODS
    # -----------------------------------------------------------------------

    def get_database_stats(self) -> dict[str, int]:
        """
        Return record counts for all tables.
        Used by the sidebar Knowledge Base Status panel.
        """
        with self._get_connection() as conn:
            return {
                "drugs":         conn.execute("SELECT COUNT(*) FROM drugs").fetchone()[0],
                "interactions":  conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0],
                "lab_reference": conn.execute("SELECT COUNT(*) FROM lab_reference").fetchone()[0],
                "icd_codes":     conn.execute("SELECT COUNT(*) FROM icd_codes").fetchone()[0],
            }

    def health_check(self) -> tuple[bool, str]:
        """
        Verify database connectivity and basic integrity.
        Used by the startup health check script and sidebar Tool Status panel.

        Returns:
            (is_healthy: bool, detail_message: str)
        """
        try:
            with self._get_connection() as conn:
                stats = self.get_database_stats()
                total = sum(stats.values())
                return True, f"{total} records across {len(stats)} tables"
        except Exception as exc:
            return False, str(exc)


# ===========================================================================
# MODULE-LEVEL SINGLETON
# ===========================================================================

_sqlite_tool_instance: SQLiteTool | None = None


def get_sqlite_tool() -> SQLiteTool:
    """
    Return the module-level SQLiteTool singleton.
    Constructs and seeds the database on first call.
    """
    global _sqlite_tool_instance
    if _sqlite_tool_instance is None:
        _sqlite_tool_instance = SQLiteTool()
    return _sqlite_tool_instance


# ===========================================================================
# STANDALONE EXECUTION — database seeding / verification
# ===========================================================================

if __name__ == "__main__":
    import json

    print("=" * 60)
    print("MediGuard AI — SQLite Tool Standalone Test")
    print("=" * 60)

    tool = SQLiteTool()

    # Health check
    ok, detail = tool.health_check()
    print(f"\n✅ Health check: {'PASS' if ok else 'FAIL'} — {detail}")

    # Database stats
    stats = tool.get_database_stats()
    print("\n📊 Database statistics:")
    for table, count in stats.items():
        print(f"   {table}: {count} records")

    # Test queries
    test_cases = [
        ("Drug interaction query", "warfarin aspirin interaction risk and management"),
        ("Drug information query", "metformin dosing renal impairment CKD"),
        ("Lab reference query", "normal range serum creatinine kidney function"),
        ("ICD code query", "ICD-10 code type 2 diabetes mellitus"),
        ("Compound query", "lisinopril ACE inhibitor heart failure dosing"),
    ]

    print("\n🔍 Query tests:")
    for test_name, query in test_cases:
        result = tool.query(query)
        status = "✅" if result.success else "❌"
        print(f"\n{status} {test_name}")
        print(f"   Query: {query[:60]}...")
        print(f"   Results: {result.evidence_count} items | Latency: {result.latency_ms:.1f}ms")
        if result.evidence_items:
            top = result.evidence_items[0]
            print(f"   Top result: {top.source_display} (score: {top.relevance_score:.2f})")
            print(f"   Snippet: {top.snippet[:100]}...")
