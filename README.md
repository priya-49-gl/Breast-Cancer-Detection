# Breast Cancer Predictor (WDBC · XGBoost · SHAP · LIME)

Static web app: patient-এর 8টা feature দিলে (form বা CSV) model prediction
(Benign / Malignant), SHAP আর LIME explanation দেখায়। সব হিসাব browser-এ হয় —
কোনো Python server লাগে না, তাই Vercel-এ free-তে deploy করা যায়।

## Files
| File | কাজ |
|---|---|
| `index.html`, `style.css` | Page আর design |
| `app.js` | Input form, CSV upload, charts |
| `engine.js` | XGBoost prediction, TreeSHAP, LIME (Python-এর মতো একই algorithm) |
| `model_web.json` | আপনার trained model (notebook-এর শেষ cell দিয়ে তৈরি) |
| `sample_patient.csv` | CSV upload test করার জন্য data.csv format-এর একটা row |

## 1. নিজের model export করুন
1. Colab-এ `WDBC_with_web_export.ipynb` খুলে সব cell চালান (শেষ cell টা নতুন)।
2. শেষ cell `model_web.json` download করবে, আর নিজেই check করবে export করা
   model আর আসল model-এর prediction মেলে কিনা।
3. এই folder-এর `model_web.json` আপনার file দিয়ে replace করুন।

## 2. Local-এ test করুন
```bash
cd breast-cancer-web
python -m http.server 8000
# browser: http://localhost:8000
```
(`index.html` double-click করে খুললে কাজ করবে না — module script-এর জন্য server লাগে।)

## 3. Vercel-এ deploy
**GitHub দিয়ে:** folder-টা GitHub repo-তে push করুন → vercel.com → Add New → Project →
repo import → Framework Preset: **Other**, Build Command: খালি রাখুন → Deploy.

**CLI দিয়ে:**
```bash
npm i -g vercel
cd breast-cancer-web
vercel --prod
```

## CSV format
- Header সহ: column-এর নাম data.csv-এর মতো হলেই হবে (`radius_worst`, `concave points_mean`, ...)।
  পুরো Kaggle row (id, diagnosis, 30 features) দিলেও চলবে — দরকারি 8টা নিজে খুঁজে নেবে।
- Header ছাড়া: ঠিক এই order-এ 8টা সংখ্যা:
  `radius_worst, concave points_mean, area_se, concavity_worst, compactness_mean, texture_worst, concave points_se, smoothness_worst`

## Validation (Python vs web)
- Prediction: পুরো test set-এ সর্বোচ্চ পার্থক্য ~3e-7
- SHAP: `shap.TreeExplainer` থেকে সর্বোচ্চ পার্থক্য ~1e-6
- LIME: random sampling-এর কারণে প্রতিবার একটু আলাদা হয় (Python-এও তাই)। Weight সাধারণত ±0.02-এর মধ্যে মেলে।
  Web-এ seed fix করা, তাই একই input দিলে একই result আসবে।
- LIME rule-গুলো web-এ **original unit**-এ দেখায় (notebook-এ scaled value দেখাত)।

> শুধু research/education-এর জন্য — এটা কোনো medical diagnosis tool না।
