"""Build a plain-language overview of Phase 2 so far (PDF) for the team.

Numbers are read from results/phase2/tables/, so the PDF can be rebuilt when results change.
Run:  python -m src.phase2.make_overview
Out:  report/phase2/Group31_Phase2_Overview.pdf
"""
from __future__ import annotations

from datetime import date

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Spacer

from src.phase2 import make_proposal as mp
from src.phase2.make_proposal import GREY, RED, TAB, B, P, callout, h1, h2, subtitle, table, title
from src.utils import ROOT

OUT = ROOT / "report" / "phase2" / "Group31_Phase2_Overview.pdf"
PH = 10.8          # target value x 10.8 = pH units


def on_page(c, doc):
    c.saveState()
    c.setFont("Arial", 7.5)
    c.setFillColor(GREY)
    c.drawString(20 * mm, 10 * mm, "AI 3002 Machine Learning  |  Group 31  |  Phase 2 overview (plain language)")
    c.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")
    c.setStrokeColor(colors.HexColor("#C9D3DE"))
    c.line(20 * mm, 13 * mm, 190 * mm, 13 * mm)
    c.restoreState()


def main():
    res = pd.read_csv(TAB / "main_results.csv")
    ext = pd.read_csv(TAB / "E_gwn_vs_lgbm.csv")

    def mae(task, model):
        return float(res[(res.task == task) & (res.model == model)]["MAE"].iloc[0])

    def best(task, prefix):
        g = res[(res.task == task) & res.model.str.startswith(prefix)].sort_values("MAE").iloc[0]
        return g.model, float(g.MAE)

    def esk(task, model):
        return float(ext[(ext.task == task) & (ext.model == model)]["skill_pct"].iloc[0])

    def ph(x):
        return f"{x * PH:.3f}"

    S = mp.S
    S.clear()

    # ---------------------------------------------------------------- title
    P("Phase 2: what we have done so far, and what is left", title)
    P("AI 3002 Machine Learning, Group 31: Humna Wasim Janjua (24I-0048), Muhammad Kaif (24I-0071)", subtitle)
    P(f"Status on {date.today():%d %B %Y}. Written in plain words for the team.", subtitle)
    S.append(Spacer(1, 6))
    callout("<b>In one paragraph.</b> In Phase 1 we repeated the base paper (Chen et al. 2026), which predicts river pH "
            "from the UCI 733 dataset (37 river stations in Georgia, USA, 2016-2017). In Phase 2 we checked that work "
            "carefully, found that its high accuracy came from a shortcut, and then built an <b>honest</b> system that "
            "(1) forecasts pH 1, 3 and 7 days ahead, (2) estimates pH when there is no pH sensor, (3) says how sure it "
            "is, and (4) warns before pH goes abnormal. We tested it on <b>nine more years of real data (2018-2026)</b> "
            "that the base paper never used. Our best model, Graph WaveNet with a river-basin map, wins almost "
            "everywhere. About <b>85 %</b> of Phase 2 is done: all experiments are finished; the paper is left.")

    # ---------------------------------------------------------------- words
    P("A few words we use", h1)
    table([["Word", "Meaning in simple terms"],
           ["Error (MAE)", "How far the prediction is from the real pH, on average. Lower is better. We also give it in "
                           "pH units (for example 0.06 pH)."],
           ["Persistence", "The laziest forecast: \"tomorrow's pH = today's pH\". Any real model must beat it."],
           ["Skill", "How much lower a model's error is than the lazy forecast, in %. +15 % means 15 % less error."],
           ["Soft sensor", "Estimating pH from other cheap sensors (temperature, oxygen, conductance) when there is no "
                           "pH reading at all."],
           ["Test data", "Days the model never saw while learning. We only report results on these."],
           ["p-value", "Chance that a difference is just luck. Below 0.05 = a real difference."]],
          [32, 138])

    # ---------------------------------------------------------------- what we did
    P("What we did, step by step", h1)

    P("1. Checked the dataset against the original records", h2)
    P("<b>How:</b> we downloaded the original daily records of all 37 stations from the US Geological Survey (USGS) "
      "and matched every column of the dataset to them.")
    B(["Several columns have the <b>wrong names</b>. For example, the column called \"DO max\" (oxygen) is really "
       "the day's <b>median pH</b>, and the target called \"pH median\" is really the day's <b>maximum pH</b>.",
       "The station IDs are in the <b>wrong order</b> for 34 of the 37 stations. We fixed the order (it now matches "
       "the real records perfectly).",
       "The dataset's \"river groups\" are wrong for about half of the links (they join different rivers), so we built "
       "our own map of which stations share a river basin."])

    P("2. Found the shortcut in the base paper (leakage audit)", h2)
    P("<b>How:</b> we ran the base paper's own models again, changing one thing at a time.")
    B(["The base paper predicts today's highest pH from today's lowest and middle pH. That is easy and not useful.",
       "Used honestly (predicting <b>tomorrow</b> from today), the base paper's model is <b>worse than the lazy "
       "forecast</b>.",
       "Without any pH input, its error more than <b>doubles</b> (+125 %)."])

    P("3. Built honest forecasts and baselines", h2)
    P("<b>How:</b> every model sees only data up to today and predicts 1, 3 or 7 days ahead, or estimates pH with no "
      "pH input (soft sensor). All models are tested on the same days of 2017.")
    P("4. Trained the new models (some on Kaggle GPUs)", h2)
    table([["Model", "What it is, simply", "Where"],
           ["Ridge, LightGBM", "Classic machine-learning models; LightGBM is a strong, fast tree model", "laptop"],
           ["LSTM, TCN", "Deep learning models that read the past days in order", "Kaggle, notebook 1"],
           ["Graph WaveNet", "Deep model that also looks at <b>neighbouring stations</b> through a map (graph). "
                             "We tried 7 versions of the map", "Kaggle, notebooks 1, 3, 5"],
           ["Chronos", "A large ready-made forecasting model from Amazon, used without training", "Kaggle, notebook 2"]],
          [33, 107, 30])

    h1_lazy, h3_lazy, h7_lazy = mae("B_h1", "Persistence"), mae("B_h3", "Persistence"), mae("B_h7", "Persistence")
    rows = [["Task (2017 test days)", "Lazy forecast", "Base paper's model", "LightGBM", "Best Graph WaveNet",
             "Best error in pH"]]
    for task, label in [("B_h1", "pH 1 day ahead"), ("B_h3", "pH 3 days ahead"), ("B_h7", "pH 7 days ahead")]:
        m, v = best(task, "GraphWaveNet")
        rows.append([label, f"{mae(task, 'Persistence'):.5f}", f"{mae(task, 'Chen ensemble'):.5f}",
                     f"{mae(task, 'LightGBM (lags)'):.5f}", f"<b>{v:.5f}</b>", f"{ph(v)} pH"])
    _, gs = best("C_soft", "GraphWaveNet")
    ls = mae("C_soft", "LightGBM (lags)")
    rows.append(["No pH sensor (soft sensor)", f"{mae('C_soft', 'Station mean'):.5f}*",
                 f"{mae('C_soft', 'Chen ensemble'):.5f}", f"<b>{ls:.5f}</b>", f"{gs:.5f}", f"{ph(ls)} pH"])
    P("Results on the 2017 test days (error, lower is better)", h2)
    table(rows, [38, 24, 28, 22, 30, 28])
    P(f"* For the soft sensor the lazy reference is each station's average pH. Graph WaveNet is best at every forecast "
      f"length ({100 * (1 - best('B_h1', 'GraphWaveNet')[1] / h1_lazy):.0f} % / "
      f"{100 * (1 - best('B_h3', 'GraphWaveNet')[1] / h3_lazy):.0f} % / "
      f"{100 * (1 - best('B_h7', 'GraphWaveNet')[1] / h7_lazy):.0f} % less error than the lazy forecast). "
      "On 2017, LightGBM is best for the soft sensor.", mp.small)
    S.append(Spacer(1, 4))

    P("5. Confidence ranges (\"pH will be between X and Y\")", h2)
    P("<b>How:</b> we compared 7 methods (called conformal prediction) that turn any forecast into a range that "
      "should contain the real pH 90 % of the time.")
    B(["The simple method misses badly at some stations (as low as 42-45 % instead of 90 %).",
       "One adaptive method (<b>ACI-LW</b>) keeps its 90 % promise at every station and in <b>every year from 2018 to "
       "2026</b>."])

    P("6. Early warnings for abnormal pH", h2)
    P("<b>How:</b> \"abnormal\" means pH outside a station's usual range. We turned forecasts and ranges into alarms "
      "and counted how many abnormal days are caught and how many false alarms happen.")
    B(["With Graph WaveNet, 1 day ahead: the probability rule catches <b>84 %</b> of abnormal days; the simple rule "
       "catches <b>70 %</b> with only about <b>one false alarm per station per month</b>.",
       "3-7 days ahead, abnormal pH stays hard to predict (we say this honestly)."])

    P("7. Tested on nine new years (2018-2026)", h2)
    P("<b>How:</b> the dataset stops at the start of 2018, but the same stations kept measuring. We downloaded "
      "2018-2026 from USGS (about <b>116,000</b> new station-days, 11 times the original test set), converted it to "
      "the dataset's scale, and tested the models <b>without retraining</b>.")
    l1, g1 = esk("B_h1", "LightGBM (lags)"), esk("B_h1", "GraphWaveNet-basin-fixed")
    l3, g3 = esk("B_h3", "LightGBM (lags)"), esk("B_h3", "GraphWaveNet-basin-fixed")
    l7, g7 = esk("B_h7", "LightGBM (lags)"), esk("B_h7", "GraphWaveNet-basin-fixed")
    ls_, gs_ = esk("C_soft", "LightGBM (lags)"), esk("C_soft", "GraphWaveNet-basin-fixed")
    table([["2018-2026, skill over the lazy forecast", "1 day", "3 days", "7 days", "No pH sensor"],
           ["LightGBM", f"+{l1:.1f} %", f"+{l3:.1f} %", f"+{l7:.1f} %", f"+{ls_:.1f} %"],
           ["<b>Graph WaveNet (river-basin map)</b>", f"<b>+{g1:.1f} %</b>", f"<b>+{g3:.1f} %</b>",
            f"<b>+{g7:.1f} %</b>", f"<b>+{gs_:.1f} %</b>"]], [70, 25, 25, 25, 25])
    f6 = pd.read_csv(TAB / "F6_more_history.csv")

    def f6s(task, model):
        return float(f6[(f6.task == task) & (f6.model == model)]["skill_pct"].iloc[0])

    P("With more training years (2010-2017 instead of 2016-17, about five times more measured days):", mp.small)
    table([["2018-2026, trained on 2010-2017", "1 day", "3 days", "7 days", "No pH sensor"],
           ["LightGBM"] + [f"+{f6s(t, 'LightGBM 2010-2017'):.1f} %" for t in ["B_h1", "B_h3", "B_h7"]]
           + [f"<b>+{f6s('C_soft', 'LightGBM 2010-2017'):.1f} %</b>"],
           ["<b>Graph WaveNet (river-basin map)</b>"]
           + [f"<b>+{f6s(t, 'Graph WaveNet 2010-2017'):.1f} %</b>" for t in ["B_h1", "B_h3", "B_h7"]]
           + [f"+{f6s('C_soft', 'Graph WaveNet 2010-2017'):.1f} %"]], [70, 25, 25, 25, 25])
    B(["Trained on 2016-17, Graph WaveNet beats LightGBM on all four tasks over nine unseen years (all p &lt; 0.001).",
       "More training years help both models. With the same years, Graph WaveNet still wins all three forecasts "
       "(1 day: <b>18.6 % less error</b> than the lazy forecast, our best result); LightGBM wins the no-pH-sensor "
       "task (all differences p &lt; 0.001).",
       "Graph WaveNet also ages better: in 2026 it is still about 11-15 % better than the lazy forecast 1 day "
       "ahead, while LightGBM trained on 2016-17 has dropped to under 2 %."])

    P("8. Extra tests that make the paper stronger", h2)
    B(["<b>Station with no pH sensor at all:</b> its pH can be estimated from its own cheap sensors (error 0.16 pH) "
       "better than from its long-term average.",
       "<b>Which sensors matter:</b> for the soft sensor, dissolved oxygen and conductance matter most; temperature "
       "adds little.",
       "<b>Broken sensors:</b> a normal model fails when 10 % of days are missing; a model trained with fake gaps "
       "stays good even with 50 % missing.",
       "<b>Where and when:</b> gains are biggest in summer and in the two big river basins; at the tidal Savannah "
       "stations no model beats the lazy forecast 1 day ahead.",
       "<b>Second variable, dissolved oxygen (DO):</b> we repeated the whole method with oxygen as the target. "
       "The confidence ranges again stay at 90 % at every station for nine years. Oxygen without an oxygen sensor "
       "is estimated very well (70 % less error than the station average, about 0.4 mg/L), because water "
       "temperature largely sets oxygen. Oxygen changes slowly, so 1-3 days ahead the lazy forecast is already "
       "hard to beat; 7 days ahead the model is 11-17 % better. So the method is not pH-only.",
       "<b>More history:</b> see the second table in step 7. Five times more training data helps every model; "
       "Graph WaveNet stays the best forecaster."])

    P("9. Fair statistics", h2)
    B(["Every model is tested on exactly the same days and stations.",
       "Deep models are trained 3 times (3 seeds) and averaged; settings are chosen on validation days only, never on "
       "test days.",
       "Every \"A beats B\" claim has a significance test (Diebold-Mariano, with a correction for many tests)."])

    P("10. What did NOT help (we report this too)", h2)
    B(["Making the river map point <b>downstream</b> (notebook 5) gives the same results as the plain river-basin map. "
       "Which stations share a river matters; the direction does not (daily data is too coarse to see water travel).",
       "A map <b>learned by the model</b> helped a little on 2017 but aged worse over 2018-2026 than the fixed "
       "river-basin map.",
       "Chronos (the big ready-made model) does not beat LightGBM 1 day ahead without training on our data.",
       "Copying a neighbour's pH to a station without a sensor makes things worse."])

    # ---------------------------------------------------------------- left
    P("What is left", h1)
    table([["#", "Task", "Effort", "Status"],
           ["1", "All Kaggle notebooks (1 to 6)", "-", "<b>done</b>"],
           ["2", "Commit the latest results (notebooks 5 and 6) to GitHub", "a few minutes", "ready"],
           ["3", "Same method on dissolved oxygen instead of pH (shows the method is not pH-only)",
            "-", "<b>done</b>"],
           ["4", "<b>Write the IEEE paper</b> (at least 6 pages): introduction, related work, dataset check, method, "
                 "results, limitations, conclusion", "main work left", "not started"],
           ["5", "Optional: connect the 3D website demo to the real results for the presentation", "later",
            "design ready"]],
          [8, 104, 30, 28])

    callout("<b>Main story of our paper:</b> the published accuracy on this dataset came from a shortcut. Done "
            "honestly, a graph model that knows which stations share a river forecasts pH best, gives confidence "
            "ranges that stay correct for nine years, and gives useful early warnings, all checked on 2018-2026 "
            "data that the base paper never used.", RED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title="Group 31 Phase 2 overview", author="Group 31")
    doc.build(S, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
