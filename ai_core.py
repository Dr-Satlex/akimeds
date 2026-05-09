# akimeds_app/ai_core.py
import json
import re
import threading
from groq import Groq
from config import DIFFICULTY_SETTINGS

class MedicalAI:
    def __init__(self, api_key: str):
        self.client = Groq(api_key=api_key)
        self.case_queue   = []
        self.current_case = None
        self.result_data  = None
        self.result_ready = False
        self.error_msg    = None
        self.busy         = False

        self.primary_model  = "meta-llama/llama-4-scout-17b-16e-instruct" 
        self.fallback_model = "llama-3.3-70b-versatile"
        self.sim_model      = "llama-3.1-8b-instant"

    def _extract_json(self, text: str, is_array=False) -> str:
        text = text.replace("```json", "").replace("```", "").strip()
        start_char, end_char = ('[', ']') if is_array else ('{', '}')
        start = text.find(start_char)
        end = text.rfind(end_char) + 1
        
        if start != -1 and end > 0:
            return text[start:end]
        raise ValueError(f"No valid JSON {'array' if is_array else 'object'} found.")

    def fetch_cases_async(self, specialty: str, difficulty: str):
        self.case_queue = [] 
        self.error_msg = None
        self.busy = True

        def _run():
            cfg = DIFFICULTY_SETTINGS.get(difficulty, DIFFICULTY_SETTINGS["RESIDENT"])
            prompt = f"""You are a Board-Certified Emergency Medicine Examiner.
SPECIALTY: {specialty}
DIFFICULTY: {cfg['complexity']}

Generate EXACTLY 3 highly realistic, clinically accurate patient cases.
CRITICAL SAFETY RULE: Do NOT generate cases involving sexual assault, rape, or explicit violence to ensure API compliance. Keep it strictly physiological and medical.

Return ONLY a raw JSON array:
[
  {{
    "demographics": "Age Sex",
    "complaint": "Chief complaint",
    "initial_vitals": {{"HR":"int","BP":"sys/dia","SpO2":"int","RR":"int","Temp":"float"}},
    "rhythm": "NSR|STEMI|NSTEMI|AFIB|SVT|VTACH|VFIB|BRADYCARDIA|HEART_BLOCK|ASYSTOLE",
    "history": "Detailed HPI + PMH",
    "exam_findings": "Key physical findings",
    "correct_pathway": "Step-by-step definitive management",
    "diagnosis": "Primary diagnosis",
    "category": "CARDIAC|RESPIRATORY|NEURO|TRAUMA|TOXIC|SEPSIS|METABOLIC|SURGICAL"
  }}
]"""
            try:
                try:
                    res = self.client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model=self.primary_model, temperature=cfg["temp"], max_tokens=3000
                    )
                except:
                    res = self.client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model=self.fallback_model, temperature=cfg["temp"], max_tokens=3000
                    )
                
                raw = self._extract_json(res.choices[0].message.content, is_array=True)
                self.case_queue = json.loads(raw)
            except Exception as e:
                self.error_msg = f"Case generation failed: {str(e)[:120]}"
            finally:
                self.busy = False

        threading.Thread(target=_run, daemon=True).start()

    def simulate_action_async(self, action: str, actions_taken: list, score: int):
        self.busy = True
        self.result_ready = False
        def _run():
            # Format history to show the AI exactly what it has already processed
            history_str = "\n".join([f"{i+1}. {act}" for i, act in enumerate(actions_taken[:-1])]) if len(actions_taken) > 1 else "None"
            
            prompt = f"""You are the backend physiological engine for a medical simulator.
PATIENT BASELINE: {json.dumps(self.current_case)}
PREVIOUS ACTIONS TAKEN (Do not evaluate these again): {history_str}

LATEST ACTION TO EVALUATE: "{action}"

CRITICAL ENGINE RULES:
1. DO NOT REPEAT YOURSELF. Evaluate ONLY the LATEST ACTION. If it is redundant, state that.
2. IF THE USER ASKS FOR TEST RESULTS (e.g., "tell urine test", "get lab results"), you MUST invent the realistic numerical/clinical results based on the patient's condition and output them in the 'attending_feedback' or 'clinical_update'. Do not say "waiting for results".
3. Shift vitals logically based on the latest action.

Return ONLY a JSON object:
{{
  "vitals": {{"HR":"int","BP":"sys/dia","SpO2":"int","RR":"int","Temp":"float"}},
  "rhythm": "NSR|STEMI|NSTEMI|AFIB|SVT|VTACH|VFIB|BRADYCARDIA|HEART_BLOCK|ASYSTOLE|FLATLINE",
  "clinical_update": "Objective monitor changes in 15 words max",
  "status": "STABLE|DETERIORATING|CRITICAL|FLATLINE",
  "attending_feedback": "Precise feedback or lab test results for the newest action",
  "case_resolved": true|false,
  "action_score": integer_between_-15_and_10,
  "diagnosis_hint": "Subtle hint if needed"
}}"""
            try:
                res = self.client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model=self.sim_model, temperature=0.25, max_tokens=400
                )
                raw = self._extract_json(res.choices[0].message.content)
                self.result_data = json.loads(raw)
            except Exception as e:
                self.result_data = {
                    "vitals": self.current_case.get("initial_vitals", {}), "rhythm": "NSR",
                    "clinical_update": f"Simulation glitch: {str(e)[:60]}",
                    "status": "DETERIORATING", "attending_feedback": "System error.",
                    "case_resolved": False, "action_score": 0, "diagnosis_hint": ""
                }
            finally:
                self.result_ready = True
                self.busy = False
        threading.Thread(target=_run, daemon=True).start()

    def generate_debrief_async(self, case, actions_taken, final_status, score):
        self.busy = True
        self.result_ready = False
        def _run():
            prompt = f"""You are a Senior Attending conducting a case debrief.
CASE: {json.dumps(case)}
OUTCOME: {final_status} | SCORE: {score}/100
ACTIONS: {actions_taken}

Return ONLY JSON:
{{
  "diagnosis": "Correct diagnosis",
  "key_learning": "Most important pearl",
  "what_went_well": "Specific correct actions",
  "missed_steps": "Critical steps missed",
  "guidelines": "Relevant guidelines",
  "grade": "A|B|C|D|F",
  "grade_reason": "One sentence explaining grade",
  "further_reading": "Topic to review"
}}"""
            try:
                try:
                    res = self.client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model=self.primary_model, temperature=0.4, max_tokens=800
                    )
                except:
                    res = self.client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model=self.fallback_model, temperature=0.4, max_tokens=800
                    )
                raw = self._extract_json(res.choices[0].message.content)
                self.result_data = json.loads(raw)
                self.result_data["_type"] = "debrief"
            except Exception as e:
                self.result_data = {
                    "_type": "debrief", "diagnosis": "Unknown", "key_learning": "Review pathway.",
                    "what_went_well": "N/A", "missed_steps": f"Debrief error: {str(e)[:60]}",
                    "guidelines": "N/A", "grade": "C", "grade_reason": "System Error.",
                    "further_reading": "N/A"
                }
            finally:
                self.result_ready = True
                self.busy = False
        threading.Thread(target=_run, daemon=True).start()