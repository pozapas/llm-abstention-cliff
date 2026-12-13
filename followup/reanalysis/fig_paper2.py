"""R1 figures 2-4 for Paper 2 (copied from code/fig_paper2.py; run from any directory)."""
import argparse, sys, os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import ticker as mticker
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch, Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from paper_style import apply_style, PALETTE, cmap_heat, cmap_seq, despine
except ImportError:
    PALETTE = {
        "ink": "#10262C",
        "slate": "#5E7178",
        "teal": "#1FA391",
        "coral": "#F05A3F",
        "gold": "#F5B33C",
        "plum": "#70477E",
        "blue": "#3B6EA8",
        "paper": "#FFFFFF",
        "soft": "#F6F3EC",
    }
    cmap_heat = mcolors.LinearSegmentedColormap.from_list(
        "paper_heat", [PALETTE["soft"], PALETTE["gold"], PALETTE["coral"]]
    )
    cmap_seq = mcolors.LinearSegmentedColormap.from_list(
        "paper_seq", [PALETTE["soft"], PALETTE["teal"], PALETTE["ink"]]
    )
    def apply_style():
        plt.rcParams.update({
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
        })
    def despine(ax, left=True, bottom=True):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if left:
            ax.spines["left"].set_visible(False)
        if bottom:
            ax.spines["bottom"].set_visible(False)
try:
    import statsmodels.api as sm
except ImportError:
    sm = None
apply_style()
P=PALETTE
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"R1"/"analysis"/"out"/"figs"; OUT.mkdir(parents=True,exist_ok=True)
def save(fig,n):
    fig.patch.set_facecolor("white")
    fig.savefig(OUT/(n+".png"), dpi=300, bbox_inches="tight", facecolor="white", transparent=False)
    fig.savefig(OUT/(n+".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig); print("saved",n)

def axis_label(ax,xlabel=None,ylabel=None,fontsize=10.5,pad=10):
    if xlabel is not None:
        ax.set_xlabel(xlabel,fontsize=fontsize,color=P["ink"],fontweight="bold",labelpad=pad)
    if ylabel is not None:
        ax.set_ylabel(ylabel,fontsize=fontsize,color=P["ink"],fontweight="bold",labelpad=pad)

M=pd.read_csv(ROOT/"results"/"llm_bench"/"model_metrics.csv")
RAW=pd.read_csv(ROOT/"results"/"llm_bench"/"raw.csv")
RAW=RAW[RAW["pred"].isin(["worn","not_worn","not_stated"])]
def to01(s): return np.where(s=="worn",1.0,np.where(s=="not_worn",0.0,np.nan))
def est(h,head):
    if sm is None: return np.nan
    m=~np.isnan(h); y=head[m]; x=h[m]
    if len(np.unique(x))<2 or y.sum()<3: return np.nan
    try: return np.exp(sm.Logit(y,sm.add_constant(x)).fit(disp=False).params[1])
    except: return np.nan
g=RAW.drop_duplicates("annotation_id")[["annotation_id","gold","head"]]
orGOLD=est(to01(g["gold"].to_numpy()),g["head"].to_numpy(float))
dOR={}
for m,gm in RAW.groupby("model"):
    gm=gm.set_index("annotation_id").reindex(g["annotation_id"])
    dOR[m.split("/")[-1]]=est(to01(gm["pred"].to_numpy()),g["head"].to_numpy(float))
M["dOR"]=M["model"].map(dOR)
CLIFF=["llama-3.2-1b-instruct","llama-3.2-3b-instruct","mistral-nemo"]
M["cliff"]=M["model"].isin(CLIFF)

# ---- F1: two-layer error DAG ----
def _f1_advanced():
    fig,ax=plt.subplots(figsize=(12.4,7.4))
    fig.subplots_adjust(left=0.035,right=0.985,bottom=0.04,top=0.96)
    ax.set_xlim(0,12.4); ax.set_ylim(0,7.4); ax.axis("off")

    soft=P.get("soft","#F6F3EC"); blue=P.get("blue","#3B6EA8")
    for x0,w,label,color in [
        (0.35,3.05,"Target process",P["teal"]),
        (3.55,3.05,"L1: documentation / missingness",P["gold"]),
        (6.75,5.25,"L2: extraction and abstention",P["plum"]),
    ]:
        ax.add_patch(Rectangle((x0,1.35),w,5.28,fc=mcolors.to_rgba(color,0.055),ec="none",zorder=0))
        ax.text(x0+0.16,6.43,label,ha="left",va="center",fontsize=9.2,color=color,fontweight="bold")

    pos={
        "X":(1.18,5.62), "H":(2.28,4.42), "D":(4.60,4.42),
        "R":(4.60,2.50), "T":(6.42,2.50), "G":(8.08,4.00),
        "E":(8.24,1.48), "Hhat":(10.35,2.50),
    }

    def label_box(x,y,text,color=P["slate"],fs=8.2,ha="center"):
        ax.text(x,y,text,ha=ha,va="center",fontsize=fs,color=color,
                bbox=dict(boxstyle="round,pad=0.16",fc="white",ec="none",alpha=0.92),zorder=7)

    def circle_node(key,text,edge,fill,dashed=False):
        x,y=pos[key]
        ax.add_patch(Circle((x,y),0.70,fc=mcolors.to_rgba(fill,0.10),ec=edge,lw=2.3,
                            linestyle=(0,(4,3)) if dashed else "-",zorder=4))
        ax.text(x,y,text,ha="center",va="center",fontsize=9.2,fontweight="bold",color=edge,zorder=5)

    def box_node(key,text,edge,fill,w=1.62,h=0.84,dashed=False,double=False,fs=8.7):
        x,y=pos[key]
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,
                    boxstyle="round,pad=0.03,rounding_size=0.12",
                    fc=mcolors.to_rgba(fill,0.10),ec=edge,lw=2.0,
                    linestyle=(0,(4,3)) if dashed else "-",zorder=4))
        if double:
            inset=0.08
            ax.add_patch(FancyBboxPatch((x-w/2+inset,y-h/2+inset),w-2*inset,h-2*inset,
                        boxstyle="round,pad=0.02,rounding_size=0.09",
                        fc="none",ec=mcolors.to_rgba(edge,0.75),lw=0.9,zorder=5))
        ax.text(x,y,text,ha="center",va="center",fontsize=fs,fontweight="bold",color=edge,zorder=6)

    def edge(a,b,color,lw=2.0,rad=0,ls="-",alpha=1.0,label=None,label_xy=None,fs=8.0):
        ax.add_patch(FancyArrowPatch(pos[a],pos[b],arrowstyle="-|>",mutation_scale=15,lw=lw,
                    color=color,linestyle=ls,alpha=alpha,connectionstyle=f"arc3,rad={rad}",
                    shrinkA=20,shrinkB=20,zorder=2))
        if label and label_xy:
            label_box(label_xy[0],label_xy[1],label,color=color,fs=fs)

    box_node("X",r"$X_i$"+"\ncase context\nage, crash, severity",P["slate"],soft,w=1.72,h=0.92,fs=8.1)
    circle_node("H",r"$H_i$"+"\ntrue helmet\nstatus\n(latent)",P["teal"],P["teal"],dashed=True)
    circle_node("D",r"$D_i$"+"\nhead/face\ninjury\n(observed)",P["coral"],P["coral"])
    box_node("R",r"$R_i$"+"\nhelmet status\nin narrative?",P["gold"],P["gold"],w=1.76,h=0.92,fs=8.4)
    box_node("T",r"$T_i$"+"\nNEISS narrative\nobserved text",blue,blue,w=1.70,h=0.92,fs=8.3)
    box_node("G",r"$G_i$"+"\nhuman gold\nthree-state label",P["ink"],soft,w=1.82,h=0.92,double=True,fs=8.1)
    box_node("E",r"$E_i^{(m)}$"+"\nfabrication\nchannel",P["plum"],P["plum"],w=1.78,h=0.88,dashed=True,fs=8.2)
    box_node("Hhat",r"$\widehat{H}_i^{(m)}$"+"\nLLM label\nworn / not worn\n/ not stated",
             P["plum"],P["plum"],w=2.05,h=1.10,double=True,fs=8.0)

    edge("X","H",P["slate"],lw=1.4,alpha=0.72,rad=0.04)
    edge("X","D",P["slate"],lw=1.4,alpha=0.62,rad=-0.13)
    edge("X","R",P["slate"],lw=1.2,alpha=0.50,rad=0.13)
    edge("H","D",P["ink"],lw=2.4,label=r"downstream OR $\theta_d$ (descriptive)",label_xy=(3.44,4.86),fs=8.1)
    edge("H","R",P["teal"],lw=2.2,rad=-0.06,label="helmet status can be recorded",label_xy=(3.02,3.20),fs=7.7)
    edge("D","R",P["coral"],lw=2.8,label=r"L1: documentation collider $\kappa$",label_xy=(5.50,3.24),fs=8.1)
    edge("D","T",P["coral"],lw=1.9,alpha=0.85,rad=-0.06,label="injury context enters text",label_xy=(6.50,3.76),fs=7.6)
    edge("R","T",P["gold"],lw=2.4,label="helmet mention gate",label_xy=(5.52,2.86),fs=7.9)
    edge("T","G",P["slate"],lw=1.7,rad=0.18,label="adjudicated audit",label_xy=(7.34,3.20),fs=7.7)
    edge("T","Hhat",P["plum"],lw=2.2,label="model reads narrative",label_xy=(8.52,2.88),fs=8.0)
    edge("R","E",P["gold"],lw=1.8,rad=-0.08,ls=(0,(3,2)),alpha=0.90,
         label=r"silent stratum $R_i=0$",label_xy=(6.46,1.18),fs=7.6)
    edge("D","E",P["plum"],lw=2.6,rad=-0.23,ls=(0,(5,3)),
         label=r"L2: outcome-dependent error $\alpha_D^{(m)}$",label_xy=(7.14,2.05),fs=8.1)
    edge("E","Hhat",P["plum"],lw=2.4,rad=0.10,ls=(0,(5,3)),label="fabricated assertion",label_xy=(9.48,1.58),fs=7.8)

    ax.text(pos["R"][0]-0.86,pos["R"][1]-0.63,"collider",ha="center",va="center",
            fontsize=7.8,color=P["gold"],fontweight="bold")
    ax.plot([pos["H"][0]+0.68,pos["R"][0]-0.78],[pos["H"][1]-0.48,pos["R"][1]+0.36],
            color=P["gold"],lw=5,alpha=0.10,zorder=1)
    ax.plot([pos["D"][0],pos["R"][0]],[pos["D"][1]-0.70,pos["R"][1]+0.46],
            color=P["gold"],lw=5,alpha=0.10,zorder=1)

    total_n=len(g); silent_n=int((g["gold"]=="not_stated").sum()); silent_pct=100*silent_n/total_n
    capable=M[~M["cliff"]]; cliff=M[M["cliff"]]
    cap_hall=100*capable["halluc"].mean(); cap_abst=100*capable["abstain"].mean(); cliff_hall=100*cliff["halluc"].mean()
    ax.add_patch(FancyBboxPatch((0.42,0.04),11.55,0.72,
                boxstyle="round,pad=0.04,rounding_size=0.08",
                fc=mcolors.to_rgba(soft,0.88),ec=mcolors.to_rgba(P["slate"],0.22),lw=0.9,zorder=1))
    ax.text(0.64,0.56,
            f"Gold audit: n={total_n:,}; silent narratives R=0: {silent_n:,} ({silent_pct:.1f}%).  "
            f"Capable models: hall. {cap_hall:.1f}%, abst. {cap_abst:.1f}%; cliff models: hall. {cliff_hall:.1f}%.",
            ha="left",va="center",fontsize=8.1,color=P["ink"],fontweight="bold",zorder=7)
    ax.text(0.64,0.28,
            r"L2 test on silent text: $\mathrm{logit}\ Pr(\widehat{H}_i^{(m)} \ne \mathrm{not\ stated}\mid R_i=0)"
            r"=\alpha_0^{(m)}+\alpha_D^{(m)}D_i+\cdots$; nonzero $\alpha_D$ means outcome-correlated hallucination.",
            ha="left",va="center",fontsize=7.6,color=P["slate"],zorder=7)

    fig.text(0.055,0.962,"Two-layer DAG for outcome-dependent extraction error",
             fontsize=18,fontweight="bold",color=P["ink"])
    fig.text(0.055,0.918,
             "Helmet documentation is an outcome-conditioned collider; at the abstention cliff, the LLM adds a second outcome-conditioned measurement channel.",
             fontsize=10.6,color=P["slate"])
    save(fig,"P2_F1_two_layer_dag.png")

def _f1_drawio_blueprint():
    fig,ax=plt.subplots(figsize=(22.0,13.2))
    fig.subplots_adjust(left=0.02,right=0.985,bottom=0.035,top=0.96)
    ax.set_xlim(0,22); ax.set_ylim(0,13.2); ax.axis("off")

    soft=P.get("soft","#F6F3EC"); blue=P.get("blue","#3B6EA8")
    l2="#3F6673"
    band_y, band_h = 3.00, 7.60
    bands=[
        (0.65,5.00,"A. Target process",P["teal"]),
        (6.10,5.30,"B. L1 documentation / missingness",P["gold"]),
        (12.00,9.10,"C. L2 extraction and abstention",l2),
    ]
    for x,w,label,color in bands:
        ax.add_patch(Rectangle((x,band_y),w,band_h,fc=mcolors.to_rgba(color,0.055),ec="none",zorder=0))
        ax.text(x+0.26,10.34,label,ha="left",va="center",fontsize=16.5,
                color=color,fontweight="bold",zorder=6)

    pos={
        "X":(2.50,9.05), "H":(4.00,7.00), "D":(8.70,7.00),
        "R":(7.35,4.55), "T":(11.10,4.55), "G":(15.00,7.75),
        "E":(15.30,3.55), "Hhat":(19.20,5.20),
    }

    def box(key,text,edge,fill,w=2.05,h=1.05,fs=14,dashed=False,double=False):
        x,y=pos[key]
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,
                    boxstyle="round,pad=0.06,rounding_size=0.14",
                    fc=mcolors.to_rgba(fill,0.10),ec=edge,lw=3.2,
                    linestyle=(0,(5,4)) if dashed else "-",zorder=5))
        if double:
            inset=0.09
            ax.add_patch(FancyBboxPatch((x-w/2+inset,y-h/2+inset),w-2*inset,h-2*inset,
                        boxstyle="round,pad=0.04,rounding_size=0.10",
                        fc="none",ec=mcolors.to_rgba(edge,0.72),lw=1.6,zorder=6))
        ax.text(x,y,text,ha="center",va="center",fontsize=fs,fontweight="bold",
                color=edge,linespacing=1.18,zorder=7)

    def circle(key,text,edge,fill,r=0.78,fs=15,dashed=False):
        x,y=pos[key]
        ax.add_patch(Circle((x,y),r,fc=mcolors.to_rgba(fill,0.12),ec=edge,lw=3.4,
                            linestyle=(0,(6,4)) if dashed else "-",zorder=5))
        ax.text(x,y,text,ha="center",va="center",fontsize=fs,fontweight="bold",
                color=edge,linespacing=1.14,zorder=7)

    def badge(x,y,label,color):
        ax.text(x,y,label,ha="center",va="center",fontsize=12.5,fontweight="bold",
                color=color,bbox=dict(boxstyle="round,pad=0.25",fc="white",ec=color,lw=2.2),
                zorder=9)

    def edge(a,b,color,bid=None,bxy=None,lw=3.2,rad=0,ls="-",alpha=1.0,shrinkA=31,shrinkB=31):
        ax.add_patch(FancyArrowPatch(pos[a],pos[b],arrowstyle="-|>",mutation_scale=26,lw=lw,
                    color=color,linestyle=ls,alpha=alpha,connectionstyle=f"arc3,rad={rad}",
                    shrinkA=shrinkA,shrinkB=shrinkB,zorder=3))
        if bid and bxy:
            badge(bxy[0],bxy[1],bid,color)

    box("X",r"$X_i$"+"\ncase context\nage, crash,\nseverity",P["slate"],soft,w=2.55,h=1.32,fs=14.2)
    circle("H",r"$H_i$"+"\ntrue helmet\nstatus\nlatent",P["teal"],P["teal"],r=1.00,fs=15.2,dashed=True)
    circle("D",r"$D_i$"+"\nhead / face\ninjury\nobserved",P["coral"],P["coral"],r=1.00,fs=15.2)
    box("R",r"$R_i$"+"\nhelmet status\nin narrative?",P["gold"],P["gold"],w=2.65,h=1.30,fs=14.8)
    box("T",r"$T_i$"+"\nNEISS narrative\nobserved text",blue,blue,w=2.65,h=1.30,fs=14.8)
    box("G",r"$G_i$"+"\nhuman gold\nthree-state label",P["ink"],soft,w=2.70,h=1.36,fs=14.6,double=True)
    box("E",r"$E_i^{(m)}$"+"\nLLM fabrication\nchannel",l2,l2,w=2.72,h=1.22,fs=14.0,dashed=True)
    box("Hhat",r"$\widehat{H}_i^{(m)}$"+"\nLLM label\nworn / not_worn\n/ not_stated",
        l2,l2,w=3.05,h=1.58,fs=14.2,double=True)

    edge("X","H",P["slate"],"C1",(3.00,8.06),lw=2.4,rad=0.04,alpha=0.65)
    edge("X","D",P["slate"],"C2",(5.18,8.60),lw=2.4,rad=-0.10,alpha=0.56)
    edge("X","R",P["slate"],"C3",(4.20,5.72),lw=2.2,rad=0.10,alpha=0.50)
    edge("H","D",P["ink"],"E1",(6.20,7.42),lw=4.2,shrinkA=38,shrinkB=42)
    edge("H","R",P["teal"],"E2",(5.30,5.58),lw=3.7,rad=-0.04,shrinkA=42,shrinkB=48)
    edge("D","R",P["coral"],"E3",(8.12,5.34),lw=4.2,shrinkA=42,shrinkB=48)
    edge("D","T",P["coral"],"E4",(9.80,5.88),lw=3.3,rad=-0.08,alpha=0.92,shrinkA=42,shrinkB=48)
    edge("R","T",P["gold"],"E5",(9.22,4.92),lw=4.0,shrinkA=50,shrinkB=50)
    edge("T","G",P["slate"],"E6",(12.88,6.18),lw=3.1,rad=0.12,alpha=0.86,shrinkA=45,shrinkB=52)
    edge("T","Hhat",l2,"E7",(14.25,5.28),lw=4.1,shrinkA=54,shrinkB=112)
    edge("R","E",P["gold"],"E8",(11.02,3.20),lw=3.2,rad=-0.12,ls=(0,(5,4)),alpha=0.92,shrinkA=50,shrinkB=52)
    edge("D","E",l2,"E9",(11.70,5.80),lw=4.1,rad=-0.18,ls=(0,(7,5)),alpha=0.95,shrinkA=44,shrinkB=56)
    edge("E","Hhat",l2,"E10",(17.20,3.72),lw=4.1,rad=0.10,ls=(0,(7,5)),alpha=0.95,shrinkA=52,shrinkB=112)

    ax.text(7.32,3.38,"collider:\nH -> R <- D",ha="center",va="center",
            fontsize=13.2,color=P["gold"],fontweight="bold",linespacing=1.05,zorder=8)
    ax.text(12.85,2.62,r"silent stratum: $R_i=0$",ha="center",va="center",
            fontsize=13.2,color=P["gold"],fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18",fc="white",ec="none",alpha=0.92),zorder=8)

    total_n=len(g); silent_n=int((g["gold"]=="not_stated").sum()); silent_pct=100*silent_n/total_n
    capable=M[~M["cliff"]]; cliff=M[M["cliff"]]
    cap_hall=100*capable["halluc"].mean(); cap_abst=100*capable["abstain"].mean(); cliff_hall=100*cliff["halluc"].mean()

    ax.add_patch(FancyBboxPatch((0.65,0.22),20.45,2.05,
                boxstyle="round,pad=0.06,rounding_size=0.10",
                fc=mcolors.to_rgba(soft,0.92),ec=mcolors.to_rgba(P["slate"],0.25),lw=1.2,zorder=1))
    ax.text(0.95,1.98,
            f"Study anchor: n={total_n:,}; silent narratives R=0: {silent_n:,} ({silent_pct:.1f}%).  "
            f"Capable models: hallucination {cap_hall:.1f}%, abstention {cap_abst:.1f}%; cliff models: hallucination {cliff_hall:.1f}%.",
            ha="left",va="center",fontsize=13.0,color=P["ink"],fontweight="bold",zorder=7)

    left_notes=[
        ("C1-C3","Case context can affect helmet use, injury, and documentation."),
        ("E1",r"H -> D: downstream helmet-injury OR $\theta_d$; descriptive benchmark."),
        ("E2-E3",r"H -> R <- D: L1 documentation collider; $\kappa$ is outcome dependence."),
        ("E4-E5","D and R shape the observed narrative text."),
    ]
    right_notes=[
        ("E6","T -> G: human adjudication of the three-state gold label."),
        ("E7",r"T -> Hhat: normal LLM extraction from narrative text."),
        ("E8-E10",r"On R=0 text, D can drive fabrication; $\alpha_D^{(m)}$ tests this."),
        ("Test",r"logit Pr(assert | R=0) = $\alpha_0^{(m)}+\alpha_D^{(m)}D_i+\cdots$."),
    ]
    def note_column(notes,x0,y0):
        y=y0
        for tag,text in notes:
            ax.text(x0,y,tag,ha="left",va="center",fontsize=11.8,fontweight="bold",color=P["ink"],
                    bbox=dict(boxstyle="round,pad=0.16",fc="white",ec=mcolors.to_rgba(P["slate"],0.28),lw=1.0),zorder=8)
            ax.text(x0+0.82,y,text,ha="left",va="center",fontsize=11.4,color=P["slate"],zorder=8)
            y-=0.38
    note_column(left_notes,0.95,1.55)
    note_column(right_notes,11.35,1.55)

    fig.text(0.035,0.955,"Draw.io-ready two-layer DAG for outcome-dependent extraction error",
             fontsize=24,fontweight="bold",color=P["ink"])
    fig.text(0.035,0.915,
             "Large nodes, numbered directed links, and a separate note key for reconstructing the figure without guessing.",
             fontsize=14.2,color=P["slate"])
    save(fig,"P2_F1_two_layer_dag.png")

def f1():
    return _f1_drawio_blueprint()
    fig,ax=plt.subplots(figsize=(9.4,5.6)); ax.set_xlim(0,11); ax.set_ylim(0,6); ax.axis("off")
    def node(x,y,t,c,r=0.6): ax.add_patch(Circle((x,y),r,fc="white",ec=c,lw=3,zorder=3)); ax.text(x,y,t,ha="center",va="center",fontsize=12,fontweight="bold",color=c)
    def arr(a,b,c,lw=2.4,ls="-",rad=0):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=18,lw=lw,color=c,ls=ls,connectionstyle=f"arc3,rad={rad}",shrinkA=18,shrinkB=18,zorder=2))
    node(1.6,4.5,"H\nhelmet",P["teal"]); node(5,4.5,"D\nhead\ninjury",P["coral"]); node(5,1.4,"R\nin text?",P["gold"]); node(9,1.4,"Ĥ\nLLM\nlabel",P["plum"])
    arr((1.6,4.5),(5,4.5),P["ink"]); ax.text(3.3,4.85,"protection θ",ha="center",fontsize=10,color=P["ink"])
    arr((5,4.5),(5,1.4),P["coral"],lw=3.2); ax.text(5.9,3.0,"L1: documentation\ncollider  κ",ha="left",fontsize=10,color=P["coral"],fontweight="bold")
    arr((1.6,4.5),(5,1.4),P["slate"]); arr((5,1.4),(9,1.4),P["plum"]); ax.text(7,1.05,"LLM reads text",ha="center",fontsize=9.5,color=P["slate"])
    arr((5,4.5),(9,1.4),P["plum"],lw=2.6,ls=(0,(4,3)),rad=-0.25); ax.text(8.4,3.4,"L2: LLM error may\ndepend on outcome  α_D",ha="center",fontsize=10,color=P["plum"],fontweight="bold")
    fig.text(0.06,0.95,"Two layers of outcome-dependent error",fontsize=18,fontweight="bold",color=P["ink"])
    fig.text(0.06,0.905,"Human documentation (L1) and LLM extraction (L2) can both bend with the injury outcome",fontsize=11,color=P["slate"])
    save(fig,"P2_F1_two_layer_dag.png")

# ---- R1 versions of Figures 2, 3, 4 (written 2026-12-09) ----
E2E=pd.read_csv(ROOT/"R1"/"analysis"/"out"/"w1_1_end_to_end.csv"); E2E=E2E[E2E["set"]=="panel"].set_index("model")
DIST=pd.read_csv(ROOT/"R1"/"analysis"/"out"/"w1_2_distortion.csv"); DIST=DIST[DIST["set"]=="panel"].set_index("model")
FS=8.5  # base font size at final width
def _short(s):
    for a,b in [("-instruct",""),("-preview",""),("qwen3-235b-a22b-thinking-2507","qwen3 235B think"),
        ("qwen3-235b-a22b-2507","qwen3 235B"),("qwen3.5-397b-a17b","qwen3.5 397B"),("qwen3.5-122b-a10b","qwen3.5 122B"),
        ("qwen3.5-","qwen3.5 "),("gemini-3.1-pro","gemini pro"),("claude-opus-4.8","claude opus"),
        ("deepseek-v4-pro","deepseek v4"),("llama-3.3-70b","llama 70B"),("llama-4-maverick","llama 4"),
        ("llama-3.2-3b","llama 3B"),("llama-3.2-1b","llama 1B"),("mistral-nemo","mistral nemo")]:
        s=s.replace(a,b)
    return s
def _spines(ax):
    despine(ax,left=False,bottom=False)
    for k in ("left","bottom"): ax.spines[k].set_color(mcolors.to_rgba(P["slate"],0.55))
    ax.tick_params(colors=P["slate"],labelsize=FS)

def f2():
    d=M.sort_values("kappa",ascending=False).reset_index(drop=True).copy()
    d["short"]=d["model"].map(_short)
    d=d.join(E2E[["parse_failures","e2e_kappa","cond_kappa","silent_assert_rate"]],on="model")
    assert np.allclose(d["kappa"],d["cond_kappa"]) and np.allclose(d["halluc"],d["silent_assert_rate"],atol=1e-9)
    fig=plt.figure(figsize=(7.2,5.4),facecolor="white")
    gs=fig.add_gridspec(2,1,height_ratios=[2.0,1.45],hspace=0.07)
    ax=fig.add_subplot(gs[0]); axk=fig.add_subplot(gs[1],sharex=ax)
    x=np.arange(len(d)); n_cap=int((~d["cliff"]).sum())
    abst=100*d["abstain"].to_numpy(); hall=100*d["halluc"].to_numpy()
    ax.bar(x,abst,width=0.74,color=mcolors.to_rgba(P["teal"],0.86),edgecolor=P["ink"],lw=0.5,label="Abstained (correct)")
    ax.bar(x,hall,bottom=abst,width=0.74,color=mcolors.to_rgba(P["coral"],0.90),edgecolor=P["ink"],lw=0.5,label="Asserted helmet status")
    ax.set_ylim(0,100); ax.set_xlim(-0.7,len(d)-0.3)
    ax.set_ylabel("Silent narratives (%)",fontsize=FS+0.5,color=P["ink"],fontweight="bold")
    ax.set_yticks([0,25,50,75,100]); ax.grid(axis="y",color=mcolors.to_rgba(P["slate"],0.18),lw=0.6)
    ax.tick_params(axis="x",bottom=False,labelbottom=False)
    ax.legend(loc="lower left",bbox_to_anchor=(0.0,1.01),ncol=2,frameon=False,fontsize=FS)
    for i,r in d[d["cliff"]].iterrows():
        ax.text(i,abst[i]+hall[i]/2,f"{hall[i]:.0f}%",ha="center",va="center",rotation=90,fontsize=FS,color="white",fontweight="bold")
    col=[P["coral"] if c else P["teal"] for c in d["cliff"]]
    axk.scatter(x,d["kappa"],s=34,c=col,edgecolor=P["ink"],lw=0.5,zorder=3,marker="o",label="Kappa, parsed outputs only")
    pf=d["parse_failures"]>0
    axk.scatter(x[pf],d.loc[pf,"e2e_kappa"],s=34,c=[c for c,f in zip(col,pf) if f],edgecolor=P["ink"],lw=0.9,zorder=4,marker="D",label="Kappa, end-to-end (parse failures counted as errors)")
    for xi in x[pf]: pass
    axk.axvline(n_cap-0.5,color=P["ink"],lw=0.8,ls=(0,(5,4)))
    ax.axvline(n_cap-0.5,color=P["ink"],lw=0.8,ls=(0,(5,4)))
    axk.axhline(0.8,color=mcolors.to_rgba(P["slate"],0.45),lw=0.7,ls=(0,(4,3)))
    axk.set_ylim(0,1.05); axk.set_yticks([0,0.25,0.5,0.75,1.0])
    axk.set_ylabel("Cohen's kappa",fontsize=FS+0.5,color=P["ink"],fontweight="bold")
    axk.grid(axis="y",color=mcolors.to_rgba(P["slate"],0.18),lw=0.6)
    axk.set_xticks(x); axk.set_xticklabels(d["short"],rotation=55,ha="right",fontsize=FS-0.3)
    # neutral legend handles (colour encodes the group, not the marker type)
    from matplotlib.lines import Line2D
    h=[Line2D([],[],marker="o",ls="",mfc="white",mec=P["ink"],mew=0.6,ms=5.5,label="Kappa, parsed outputs only"),
       Line2D([],[],marker="D",ls="",mfc="white",mec=P["ink"],mew=0.9,ms=5.5,label="Kappa, end-to-end (models with parse failures)")]
    axk.legend(handles=h,loc="lower left",bbox_to_anchor=(0.0,0.0),frameon=True,framealpha=0.95,edgecolor=mcolors.to_rgba(P["slate"],0.3),fontsize=FS-0.5)
    for a in (ax,axk): _spines(a)
    fig.subplots_adjust(left=0.095,right=0.99,top=0.93,bottom=0.215)
    d[["model","kappa","e2e_kappa","parse_failures","abstain","halluc"]].to_csv(OUT/"fig2_values.csv",index=False)
    save(fig,"fig2_abstention_agreement")

def f3():
    def dor(labels,head):
        labels=np.asarray(labels); xx=np.where(labels=="worn",1.0,np.where(labels=="not_worn",0.0,np.nan))
        y=np.asarray(head,float); m=~np.isnan(xx); xx=xx[m]; y=y[m]
        c=np.array([((xx==1)&(y==1)).sum(),((xx==1)&(y==0)).sum(),((xx==0)&(y==1)).sum(),((xx==0)&(y==0)).sum()],float)
        if (c==0).any(): c=c+0.5
        a,b,cc,dd=c; lo=np.log(a*dd/(b*cc)); se=np.sqrt((1/c).sum())
        return dict(OR=float(np.exp(lo)),lo=float(np.exp(lo-1.96*se)),hi=float(np.exp(lo+1.96*se)),n_used=int(m.sum()))
    g=RAW.drop_duplicates("annotation_id")[["annotation_id","gold","head"]].copy()
    gold=dor(g["gold"].to_numpy(),g["head"].to_numpy())
    st={}
    for model,gm in RAW.groupby("model"):
        nm=model.split("/")[-1]; gm=gm.set_index("annotation_id").reindex(g["annotation_id"])
        r=dor(gm["pred"].to_numpy(),g["head"].to_numpy()); meta=M[M["model"]==nm].iloc[0]
        r.update(halluc=float(meta["halluc"])*100,abstain=float(meta["abstain"])*100,cliff=bool(meta["cliff"])); st[nm]=r
    for nm in st: assert abs(st[nm]["OR"]-DIST.loc[nm,"OR_model"])<5e-4, nm   # cross-check against W1.2
    assert abs(gold["OR"]-DIST["OR_gold"].iloc[0])<5e-4
    cap=[m for m in st if not st[m]["cliff"]]
    cor=np.array([st[m]["OR"] for m in cap]); cn=np.array([st[m]["n_used"] for m in cap])
    crat=DIST.loc[cap,"ratio"].to_numpy(); clo=DIST.loc[cap,"ci_lo"].to_numpy(); chi=DIST.loc[cap,"ci_hi"].to_numpy()
    def row(label,sub,nm,typ):
        s=st[nm]; dd=DIST.loc[nm]
        return dict(label=label,sub=sub,preserve=s["abstain"],fabricate=s["halluc"],n_used=s["n_used"],n_text=f"{s['n_used']:,}",
                    OR=s["OR"],lo=s["lo"],hi=s["hi"],type=typ,rat=dd["ratio"],rlo=dd["ci_lo"],rhi=dd["ci_hi"])
    rows=[dict(label="Human gold",sub="adjudicated",preserve=100.0,fabricate=0.0,n_used=gold["n_used"],n_text=f"{gold['n_used']:,}",
               OR=gold["OR"],lo=gold["lo"],hi=gold["hi"],type="gold",rat=np.nan,rlo=np.nan,rhi=np.nan),
          dict(label="18 capable models",sub="range over models",preserve=float(np.mean([st[m]['abstain'] for m in cap])),
               fabricate=float(np.mean([st[m]['halluc'] for m in cap])),n_used=float(np.median(cn)),n_text=f"{cn.min():,}-{cn.max():,}",
               OR=float(np.median(cor)),lo=float(cor.min()),hi=float(cor.max()),type="envelope",
               rat=float(np.median(crat)),rlo=float(clo.min()),rhi=float(chi.max()),rat_min=float(crat.min()),rat_max=float(crat.max())),
          row("mistral nemo","","mistral-nemo","fab"),row("llama 3B","parsed subset only","llama-3.2-3b-instruct","flip"),
          row("llama 1B","","llama-3.2-1b-instruct","flip")]
    rdf=pd.DataFrame(rows); rdf.to_csv(OUT/"fig3_values.csv",index=False)
    y=np.arange(len(rdf))[::-1]
    fig=plt.figure(figsize=(7.4,4.2),facecolor="white")
    gs=fig.add_gridspec(1,4,width_ratios=[2.0,0.95,1.8,1.8],wspace=0.2)
    a1,a2,a3,a4=[fig.add_subplot(gs[0,i]) for i in range(4)]
    cmap={"gold":P["ink"],"envelope":P["teal"],"fab":P["coral"],"flip":P["coral"]}
    h=0.56
    for yi,(_,r) in zip(y,rdf.iterrows()):
        c=cmap[r["type"]]
        a1.barh(yi,r["preserve"],height=h,color=mcolors.to_rgba(P["teal"],0.86),edgecolor=P["ink"],lw=0.5)
        a1.barh(yi,r["fabricate"],left=r["preserve"],height=h,color=mcolors.to_rgba(P["coral"],0.90),edgecolor=P["ink"],lw=0.5)
        if r["type"] in ("fab","flip"): a1.text(r["preserve"]+r["fabricate"]/2,yi,f"{r['fabricate']:.0f}%",ha="center",va="center",fontsize=FS-0.5,color="white",fontweight="bold")
        elif r["type"]=="envelope": a1.text(105,yi,f"{r['fabricate']:.1f}%",ha="left",va="center",fontsize=FS-1,color=P["coral"],fontweight="bold")
        a2.barh(yi,r["n_used"],height=h,color=mcolors.to_rgba(P["gold"],0.58),edgecolor=P["ink"],lw=0.5)
        a2.text(r["n_used"]+40,yi,r["n_text"] if r["type"]=="envelope" else r["n_text"],ha="left",va="center",fontsize=FS-1.5,color=P["ink"],fontweight="bold")
        lab=r["label"]; a1.text(-4,yi,lab,ha="right",va="center",fontsize=FS,color=c,fontweight="bold")
        if r["sub"]: a1.text(-4,yi-0.33,r["sub"],ha="right",va="center",fontsize=FS-1.5,color=P["slate"])
        # col 3 OR
        if r["type"]=="gold": a3.text(r["OR"],yi+0.3,f"{r['OR']:.2f}",ha="center",va="bottom",fontsize=FS-1.5,color=c,fontweight="bold")
        if r["type"]=="envelope":
            a3.hlines(yi,r["lo"],r["hi"],color=mcolors.to_rgba(c,0.8),lw=6,zorder=2)
            a3.scatter(r["OR"],yi,s=22,color=c,edgecolor=P["ink"],lw=0.5,zorder=3)
        else:
            a3.hlines(yi,r["lo"],r["hi"],color=mcolors.to_rgba(c,0.6),lw=1.8,zorder=2)
            a3.scatter(r["OR"],yi,s=34,marker="D" if r["OR"]>1 else "o",color=c,edgecolor=P["ink"],lw=0.5,zorder=3)
            a3.text(r["OR"],yi+0.3,f"{r['OR']:.2f}",ha="center",va="bottom",fontsize=FS-1.5,color=c,fontweight="bold")
        # col 4 paired ratio
        if r["type"]=="gold": continue
        if r["type"]=="envelope":
            a4.hlines(yi,r["rlo"],r["rhi"],color=mcolors.to_rgba(c,0.55),lw=1.0,zorder=2)
            a4.hlines(yi,r["rat_min"],r["rat_max"],color=mcolors.to_rgba(c,0.85),lw=6,zorder=3)
            a4.scatter(r["rat"],yi,s=22,color=c,edgecolor=P["ink"],lw=0.5,zorder=4)
        else:
            a4.hlines(yi,r["rlo"],r["rhi"],color=mcolors.to_rgba(c,0.6),lw=1.8,zorder=2)
            a4.scatter(r["rat"],yi,s=34,marker="D" if r["rat"]>1 else "o",color=c,edgecolor=P["ink"],lw=0.5,zorder=3)
            a4.text(r["rat"],yi+0.3,f"{r['rat']:.2f}",ha="center",va="bottom",fontsize=FS-1.5,color=c,fontweight="bold")
    a1.set_xlim(0,116); a1.set_xlabel("Silent narratives (%)",fontsize=FS,fontweight="bold",color=P["ink"])
    a1.set_xticks([0,50,100]); a1.set_yticks([]); a1.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.15),lw=0.6)
    a2.set_xlim(0,2000); a2.set_xticks([0,1000]); a2.set_xlabel("Cases used",fontsize=FS,fontweight="bold",color=P["ink"]); a2.set_yticks([])
    a2.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.15),lw=0.6)
    for a,lo_,hi_ in ((a3,0.3,2.4),(a4,0.4,5.5)):
        a.set_xscale("log"); a.set_xlim(lo_,hi_); a.set_yticks([]); a.xaxis.set_minor_locator(mticker.NullLocator())
        a.axvline(1,color=P["coral"],lw=0.9,zorder=1)
    a3.axvline(gold["OR"],color=P["ink"],lw=0.9,ls=(0,(5,3)),zorder=1)
    a3.xaxis.set_major_locator(mticker.FixedLocator([0.5,1,2])); a3.xaxis.set_major_formatter(mticker.FixedFormatter(["0.5","1","2"]))
    a4.xaxis.set_major_locator(mticker.FixedLocator([0.5,1,2,4])); a4.xaxis.set_major_formatter(mticker.FixedFormatter(["0.5","1","2","4"]))
    a3.set_xlabel("Recovered OR (log)",fontsize=FS,fontweight="bold",color=P["ink"])
    a4.set_xlabel("Model OR / gold OR (log)",fontsize=FS,fontweight="bold",color=P["ink"])
    for a,t in ((a1,"Missing-text\nbehavior"),(a2,"Analysis\nset"),(a3,"Downstream\nestimate"),(a4,"Paired distortion\n(OR ratio, 95% CI)")):
        a.set_title(t,fontsize=FS+0.5,fontweight="bold",color=P["ink"],pad=6); a.set_ylim(-0.6,len(rdf)-0.4)
    for a in (a1,a2,a3,a4): _spines(a)
    fig.subplots_adjust(left=0.165,right=0.99,top=0.83,bottom=0.16)
    save(fig,"fig3_downstream_association")

def _wilson_ci(k,n,z=1.959963984540054):
    p=k/n; den=1+z*z/n; cen=(p+z*z/(2*n))/den; hw=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return cen-hw,cen+hw
def newcombe_diff(k1,n1,k0,n0):
    """Newcombe hybrid-score 95% interval (method 10) for p1-p0, independent proportions."""
    p1,p0=k1/n1,k0/n0; l1,u1=_wilson_ci(k1,n1); l0,u0=_wilson_ci(k0,n0)
    d=p1-p0
    return d,d-np.sqrt((p1-l1)**2+(u0-p0)**2),d+np.sqrt((u1-p1)**2+(p0-l0)**2)

def f4():
    raw=pd.read_csv(ROOT/"results"/"llm_bench"/"raw.csv")
    raw["m"]=raw["model"].str.split("/").str[-1]
    s=raw[raw["gold"]=="not_stated"]
    rows=[]
    for m,gm in s.groupby("m"):
        a=gm["pred"].isin(["worn","not_worn"])
        d1=gm["head"]==1; d0=gm["head"]==0
        k1,n1,k0,n0=int(a[d1].sum()),int(d1.sum()),int(a[d0].sum()),int(d0.sum())
        dif,lo,hi=newcombe_diff(k1,n1,k0,n0)
        rows.append(dict(model=m,k_head1=k1,n_head1=n1,rate_head1=k1/n1,k_head0=k0,n_head0=n0,rate_head0=k0/n0,
                         diff=dif,ci_lo=lo,ci_hi=hi,ci_method="Newcombe hybrid score (method 10), 95%",group="fabricating" if m in CLIFF else "capable"))
    v=pd.DataFrame(rows)
    chk=E2E["n_silent_assert"].reindex(v["model"]).to_numpy()
    assert (v["k_head1"]+v["k_head0"]).to_numpy()==chk.astype(int) if False else ((v["k_head1"]+v["k_head0"]).to_numpy()==chk).all()
    v=v.sort_values("diff").reset_index(drop=True); v.to_csv(OUT/"fig4_values.csv",index=False)
    fig,ax=plt.subplots(figsize=(7.2,5.3)); y=np.arange(len(v))
    ax.axvline(0,color=P["ink"],lw=0.9,zorder=1)
    for i,r in v.iterrows():
        c=P["coral"] if r["group"]=="fabricating" else P["teal"]
        ax.hlines(i,100*r["ci_lo"],100*r["ci_hi"],color=c,lw=1.6,zorder=2)
        ax.scatter(100*r["diff"],i,s=30,color=c,edgecolor=P["ink"],lw=0.6,zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([_short(m) for m in v["model"]],fontsize=FS)
    ax.set_xlabel("Silent-narrative fabrication rate, head or face injury minus other injury\n(percentage points; 95% Newcombe hybrid-score interval)",fontsize=FS,fontweight="bold",color=P["ink"])
    ax.set_ylim(-0.7,len(v)-0.3); ax.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.2),lw=0.6); ax.set_axisbelow(True)
    despine(ax); ax.tick_params(colors=P["slate"],labelsize=FS)
    fig.subplots_adjust(left=0.2,right=0.98,top=0.985,bottom=0.115)
    save(fig,"fig4_outcome_dependence")

FIGURES={"f2":f2,"f3":f3,"f4":f4}
if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Generate R1 versions of Paper 2 Figures 2-4.")
    parser.add_argument("--only",nargs="+",choices=sorted(FIGURES))
    for name in (parser.parse_args().only or list(FIGURES)): FIGURES[name]()
    print("R1 FIGURES DONE")
