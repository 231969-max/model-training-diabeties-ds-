<?php
/** @var array<string, array{float, float}> $ranges valid input ranges from the model artifact */
$fields = [
    'age' => ['Age', 'years', 52],
    'physical_activity_minutes_per_week' => ['Physical activity', 'min/week', 90],
    'bmi' => ['BMI', 'kg/m²', 28.4],
    'systolic_bp' => ['Systolic blood pressure', 'mmHg', 128],
    'glucose_fasting' => ['Fasting glucose', 'mg/dL', 112],
    'glucose_postprandial' => ['Postprandial glucose', 'mg/dL', ''],
    'hba1c' => ['HbA1c', '%', ''],
];
?>
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Incomplete-record diabetes triage</title>
<style>
  body{font:16px/1.5 system-ui,sans-serif;color:#1b2733;background:#f5f7f9;margin:0}
  main{max-width:860px;margin:0 auto;padding:32px 20px}
  h1{font-size:1.6rem;margin:0 0 4px} p.sub{margin:0 0 24px;color:#4d5c6b}
  form{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;background:#fff;padding:20px;border:1px solid #d9e0e6;border-radius:8px}
  label{display:block;font-weight:600;font-size:.9rem} label small{font-weight:400;color:#4d5c6b}
  input,select{width:100%;box-sizing:border-box;padding:9px;margin-top:4px;border:1px solid #a9b6c2;border-radius:6px;font:inherit;background:#fff}
  button{grid-column:1/-1;padding:12px;border:0;border-radius:6px;background:#14507a;color:#fff;font:inherit;font-weight:600;cursor:pointer}
  button:hover{background:#0f3f61} :focus-visible{outline:3px solid #e0a100;outline-offset:2px}
  #out{margin-top:20px;background:#fff;padding:20px;border:1px solid #d9e0e6;border-radius:8px;min-height:1.5em}
  #out h2{margin:0 0 8px;font-size:1.2rem} #out h3{margin:12px 0 4px;font-size:1rem} #out ul{margin:0;padding-left:20px} .note{font-size:.85rem;color:#4d5c6b}
</style>
</head>
<body><main>
<h1>Triage with incomplete lab results</h1>
<p class="sub">Leave any field blank if it was not measured. The result is either a decision or the test to order next.</p>
<form id="f">
  <label>Family history of diabetes
    <select name="family_history_diabetes"><option value="">Not recorded</option><option value="0" selected>No</option><option value="1">Yes</option></select></label>
<?php foreach ($ranges as $name => [$lo, $hi]): [$label, $unit, $value] = $fields[$name]; ?>
  <label><?= $label ?> <small><?= "$unit, {$lo}–{$hi}" ?></small>
    <input name="<?= $name ?>" type="number" step="any" min="<?= $lo ?>" max="<?= $hi ?>" value="<?= $value ?>" placeholder="Not measured"></label>
<?php endforeach; ?>
  <label>Target coverage <select name="alpha"><option value="0.10">90%</option><option value="0.05">95%</option></select></label>
  <button>Assess record</button>
</form>
<section id="out" aria-live="polite"><span class="note">No record assessed yet.</span></section>
<p class="note">Research demonstration trained on a semi-synthetic public dataset. Not for clinical use.</p>
</main>
<script>
const NAMES={hba1c:'HbA1c',glucose_fasting:'fasting glucose',glucose_postprandial:'postprandial glucose'};
const UNIT={hba1c:'%',glucose_fasting:'mg/dL',glucose_postprandial:'mg/dL'};
const IV={low_risk:'low-risk signal',high_risk:'diabetes likely',defer:'still no decision'};
const HEAD={high_risk:'Decision: diabetes likely',low_risk:'Low-risk signal',defer:'No decision yet'};
const out=document.getElementById('out');
const add=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;out.append(e)};
document.getElementById('f').addEventListener('submit',async ev=>{
  ev.preventDefault(); const body=Object.fromEntries(new FormData(ev.target)); out.replaceChildren();
  try{
    const r=await(await fetch('/api/triage',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})).json();
    if(!r.success){add('h2','Check the input');add('p',r.error);return}
    add('h2',HEAD[r.decision]);
    if(r.next_best_test){
      const t=r.next_best_test, u=UNIT[t.test];
      add('p',`Order next: ${NAMES[t.test]}. It settles about ${Math.round(100*t.expected_resolution_rate)}% of undecided records like this one.`);
      add('h3',`What each ${NAMES[t.test]} result would mean for this record`);
      const ul=document.createElement('ul');
      for(const iv of t.decision_intervals){const li=document.createElement('li');
        li.textContent=`${iv.from}–${iv.to} ${u}: ${IV[iv.decision]}`;ul.append(li)}
      out.append(ul);
      if(!t.decision_intervals.some(iv=>iv.decision==='low_risk')) add('p','No result of this test would give a low-risk signal for this record.');
    }
    else if(r.decision==='defer') add('p','All three glucose tests are in and the record is still ambiguous. Refer to a clinician.');
    if(r.caution) add('p',r.caution);
    add('p',`Estimated probability of diabetes: ${Math.min(99.9,100*r.probability_diabetic).toFixed(1)}%. Target coverage: ${Math.round(100*r.target_coverage)}%.`);
  }catch(e){add('h2','Could not reach the API');add('p','Check that the backend container is running.')}
});
</script></body></html>
