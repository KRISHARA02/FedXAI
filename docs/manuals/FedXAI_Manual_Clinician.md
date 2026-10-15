# FedXAI user manual: Clinician (doctor)

For doctors who use FedXAI to assess patients for Alzheimer's disease. No technical knowledge is needed.

## 1. What FedXAI does for you

FedXAI looks at a patient's test results, scans and lab values and gives you two answers in a few seconds:

- **The current stage**, as three percentages: how likely the patient is to have normal thinking (cognitively normal), mild cognitive impairment (MCI) or Alzheimer's dementia.
- **The risk of developing Alzheimer's dementia** within the next 12 months and within the next 24 months.

For every answer it also shows **why**: which of the patient's findings raised the estimate and which lowered it.

You do not have to choose a diagnosis or fill in a form about the patient's stage. You record the patient's results (or bring them in from the hospital system) and FedXAI works out the rest.

FedXAI supports your judgement. It is not a diagnosis, and the decision is always yours.

## 2. Signing in and out

1. Open the FedXAI address your hospital gave you.
2. Enter the email and password your hospital administrator gave you, then press **Sign in**. If you forget the password, ask your hospital administrator to set a new one.
3. To leave, press **Sign out** at the top right. Close the browser tab when you use a shared computer.

You only ever see the patients of your own hospital.

## 3. Your screen at a glance

The menu at the top has four items:

| Menu item | What it is for |
|---|---|
| **Overview** | Your day at a glance: number of patients, today's assessments, assessments waiting for your review, recent activity |
| **Patients** | Find a patient, add a patient, open a patient's page |
| **Assessments** | Every assessment done at this hospital, newest first, and those still waiting for a doctor's review |
| **Reports** | How reliable the tool is and its limits, in plain words |

Your name and role are shown at the top right.

## 4. Overview page

- **Patients**, **Today's assessments** and **Pending review**: counts at a glance.
- **Recent assessments**: the latest results. Click a row to open that patient. **View all** takes you to the Assessments page.
- **New patient**: register a patient by hand (see section 5).
- If you see "Assessments are unavailable until a site administrator activates a model", the tool is not switched on yet at your hospital. Contact your hospital administrator.

## 5. Finding or adding a patient

Open **Patients**.

### A patient already in your log
Type the name or patient code in the search box at the top right. Click the patient's row to open their page.

### A patient registered at the hospital desk
Most patients are already registered at the hospital (they booked an appointment and received a slip).

1. In **Find a patient in the hospital records**, type the patient's name or MRN (hospital number) and press **Search hospital**.
2. Find the right person in the list (check the MRN, year of birth and sex).
3. Press **Add to my log**. The patient's page opens.

If the patient is already in your log the button says **Open** instead.

### Registering a patient by hand
Use this only when the patient is not in the hospital records.

1. Press **New patient**.
2. Enter the patient code, name, sex, year of birth and years of education. Years of education matter because test scores are read in the light of schooling.
3. If you have the patient's MRI scan as a zip file you can press **Fill from a scan** to read the details from the scan; check them before saving.
4. Press **Register and open**.

## 6. The patient page

The left side shows the patient's name, age, sex and education, and the estimated stage from the latest assessment. Below that:

- **Visit**: choose which visit you are looking at.
- **Import hospital results**: bring in today's results from the hospital (only for patients added from the hospital records).
- **+ New visit**: record a visit by hand.

The tabs:

| Tab | What you find there |
|---|---|
| **Overview** | The latest result: stage percentages, 12- and 24-month risk, what influenced it, your review, the "What-if" tool |
| **Clinical data** | Every value used for the visit, where it came from and when it was measured; vitals; MRI scans |
| **Assessments** | All assessments of this patient |
| **Explanation** | The full explanation of the result |
| **History** | How the patient's results and risk changed from visit to visit |
| **Reports** | Printable reports of each assessment |

A yellow box **Getting worse since the previous visit** appears at the top when the patient's condition has worsened (see section 13).

## 7. A visit, step by step

### Bringing in the hospital's results (recommended)
At each visit, after the nurse has taken the vitals and the tests, lab work or MRI are done:

1. Open the patient and press **Import hospital results**.
2. FedXAI creates today's visit with the latest results the hospital holds: memory and thinking test scores, blood and spinal fluid results, MRI measurements and vitals.
3. The assessment runs straight away and the result appears on the **Overview** tab.

Only results that are still current are used: test scores and MRI from the last months, lab values from the last year, blood pressure and other vitals from the last month. Older results are left out rather than used out of date. The gene test result (APOE) does not change, so it is always used.

### Entering results by hand
1. Press **+ New visit**.
2. Enter the visit date and the values you have. Leave anything not measured empty; never enter a guess.
3. **Copy values from the previous visit** fills the form from the last visit; change what is different.
4. Press **Preview result without saving** to see the result first, or **Save**, then **Run assessment** on the Overview tab.

MMSE (with age, sex and years of education) is required. If more than half of the values are missing, FedXAI will not give an estimate.

### Correcting a value
On **Clinical data** press **Edit values**, correct the value and save. Earlier assessments keep the values they were made with; run the assessment again to use the corrected value.

### MRI scans
On **Clinical data**, under **MRI scans**:

1. Press **Upload scans (.zip)** and choose the zip file of the visit's MRI images.
2. Press **Measure brain volumes**. After some minutes the brain volumes (hippocampus, entorhinal cortex, ventricles, whole brain) appear next to the normal range for the patient's age and sex.
3. Press **Use in this visit's values** to copy them into the visit.

You can look through the scan slice by slice with the arrows or the ← → keys.

## 8. Reading the result

### Estimated current stage
Three bars with percentages, for example:

- Normal cognition 8 %
- Mild cognitive impairment 71 % (most likely)
- Alzheimer's dementia 21 %

The most likely stage is marked. Read the three numbers together: 71 % MCI with 21 % dementia is a different picture from 71 % MCI with 25 % normal.

### Risk of developing Alzheimer's dementia
- **The big number** is the estimated chance of developing Alzheimer's dementia **within 24 months**, for example 34 %.
- **Within 12 months** gives the shorter-term chance. It is never higher than the 24-month one.
- **Decision threshold** (the "high-risk line") is the level above which the tool flags the patient as higher risk, for example 31 %. The ring shows where the patient is relative to it.
- **Above model decision threshold** means the patient is flagged as higher risk; **Below model decision threshold** means lower risk.

### Notes under the result
- *"No progression risk is given: the most likely current stage is Alzheimer's dementia."* The patient most likely has dementia already, so a risk of developing it does not apply.
- *"The most likely current stage is cognitively normal ... its risk is indicative only."* The risk was learned mainly from patients with MCI. For a patient who is most likely healthy, read it as a rough guide only.
- *"Data completeness: 20 / 27 variables available"* lists the results that were missing. The more are missing, the less certain the result.

## 9. How far can you trust the result?

The tool was tested on patients it had never seen before, whose later course was known.

**When most results are available** (memory tests, MRI, lab values):

- **Stage:** the tool placed about **87 in 100** patients in the same stage as the specialists' diagnosis.
- **Risk:** take one patient who went on to develop dementia within two years and one who stayed stable. In about **9 out of 10** such pairs the tool gave the higher risk to the patient who later developed dementia.

**With fewer results the tool is less reliable:**

- Without the MMSE and CDR scores, the stage was right for about **6 in 10** patients; the 24-month risk stayed almost as good.
- With only an MRI and the patient's age and sex, the stage was right for about **half** of the patients, and the risk was right in about **8 out of 10** pairs.

**At your hospital** the tool is trained with extra privacy protection, which makes it somewhat less accurate than in the tests above. The **Reports** page shows the current figures for the version in use, in the same plain terms ("Stage placed correctly", "Later developed dementia: flagged in advance", "Stayed stable: not flagged").

**Things that make a result less reliable:**

- Many results missing (see "Data completeness").
- Values entered in the wrong unit (check the unit column; brain volumes are in mm³).
- Patients very different from those the tool learned from (most were older adults seen in memory clinics in research studies).

## 10. Why the tool says what it says: the explanation bars

Under **What influenced the model estimate?** you see bars for the patient's findings:

- **Pushing the estimate higher** (red): findings that raised this patient's risk or stage, compared with an average patient. Example: *Hippocampal volume 5.9 cm³ +9 pts* means the small hippocampus raised the estimate by 9 percentage points.
- **Pushing the estimate lower** (blue): findings that lowered it. Example: *MMSE 29 −6 pts*.
- Longer bars matter more. All the bars together add up to the difference between this patient's estimate and that of an average patient.

The **Plain-language summary** says the same in one paragraph.

Keep in mind:

- The bars show what the tool **weighed**, not what **causes** the disease. A finding that raises the estimate is a reason to look closer, not proof.
- A result marked **not measured** can also appear with a small bar. That only reflects how the tool handles missing results; it is not a clinical finding.
- **View all 27 factors** shows the complete list; **View patient data** jumps to the values.
- **Detailed explanation (technical)** at the bottom of the Explanation tab is for the hospital's IT team and auditors. You can ignore it.

## 11. What-if analysis

On the **Overview** tab, **What-if analysis** lets you see how the estimate would change if one value were different, without saving anything.

1. Choose a value, for example MMSE.
2. Type a new number and press **Simulate**.
3. The new estimate appears next to the current one.

Use it to understand which result matters most, or what a pending test could change. It is a simulation, not a treatment recommendation: it does not mean that changing that value in the patient would change their real risk.

## 12. Your review and the report

Under each result:

- **Your review: Agree / Uncertain / Disagree.** Choose one, and add a note if you like (for example why you disagree). This is recorded with the assessment and helps the hospital notice when the tool stops matching doctors' judgement.
- **Export report** downloads a printable report: the patient's details, the stage and risk, the explanation, the values used, your review and the tool's version. Print it or attach it to the patient's record.

The **Reports** tab on the patient page lists the reports of every assessment.

## 13. Following a patient over time

- **History** shows each visit's estimated stage, the main test scores and the risk, with a chart once two visits have been assessed. Click a visit to open it.
- **Getting worse since the previous visit** appears on the patient page when:
  - the estimated stage moved towards dementia (for example from normal cognition to MCI);
  - the 24-month risk rose by 10 percentage points or more;
  - the MMSE fell by 3 or more points a year.

When you see it, review the patient's results and consider whether further tests, a specialist referral or a change in care is needed.

## 14. Safety notes

- FedXAI supports, and does not replace, clinical judgement. It does not make a diagnosis.
- It learned from research participants; how well it works in routine practice is still being established.
- It gives no estimate when too many results are missing, rather than guessing.
- Patient records stay in your hospital. FedXAI never sends patients' names, records or notes outside the hospital.

## 15. Common problems and what to do

| What you see | What to do |
|---|---|
| "Assessments are unavailable until a site administrator activates a model" | The tool is not switched on at your hospital yet. Contact your hospital administrator. |
| "Assessment refused: ... values are missing" | Add the missing results (MMSE is required; at least half of the values are needed). |
| "Intracranial volume is required to adjust the brain volumes" | MRI volumes were entered without the intracranial volume. Add it or remove the volumes. |
| A value is shown in orange | It is outside the accepted range. Check the number and the unit. |
| "The hospital has no current results for this patient" | Nothing recent is in the hospital system. Enter results by hand or wait until the tests are done. |
| "This patient was registered here by hand and is not linked to a hospital record" | Results cannot be imported for this patient; enter them by hand. |
| "The hospital system could not be reached" | Try again later or enter results by hand, and tell the hospital's IT team. |
| The result looks wrong | Check the values and units on **Clinical data**, then mark your review **Disagree** with a note. Quote the version shown under the result (for example unified-v1.0) when you report it. |

## 16. Glossary

| Term on screen | Meaning |
|---|---|
| CN, normal cognition | Thinking and memory within the normal range for age |
| MCI, mild cognitive impairment | Memory or thinking problems beyond normal ageing, with daily life still largely independent |
| AD, Alzheimer's dementia | Dementia due to Alzheimer's disease |
| Progression | Developing Alzheimer's dementia |
| MMSE | Mini-Mental State Examination, a 30-point test of memory and thinking |
| MoCA | Montreal Cognitive Assessment, a 30-point screening test |
| ADAS-Cog 13 | A longer memory and thinking test used in research (0–85, higher is worse) |
| CDR sum of boxes | Clinical Dementia Rating summed over six areas (0–18, higher is worse) |
| FAQ | Functional Activities Questionnaire about daily tasks (0–30, higher is worse) |
| RAVLT | Rey word-list learning test: immediate recall and forgetting |
| APOE e4 | Number of copies (0, 1 or 2) of the gene variant that raises Alzheimer's risk |
| CSF Abeta42, p-tau181, total tau | Spinal fluid markers of Alzheimer's disease |
| Plasma p-tau217 | Blood marker of Alzheimer's disease |
| Hippocampus, entorhinal cortex, amygdala | Brain areas involved in memory that shrink early in Alzheimer's |
| Ventricles | Fluid spaces in the brain that enlarge as the brain shrinks |
| Cortical thickness | Thickness of the brain's outer layer in a region |
| Intracranial volume | Size of the inside of the skull, used to adjust brain volumes for head size |
| Decision threshold | The "high-risk line" above which a patient is flagged as higher risk |
| Pts (percentage points) | How much a finding moved the estimate, e.g. +9 pts from 25 % to 34 % |
| Data completeness | How many of the 27 results were available |
| Version (e.g. unified-v1.0) | Which version of the tool gave the result; quote it when you report a problem |
