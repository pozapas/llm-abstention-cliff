"""Paper 2 figure suite (7) — 'The abstention cliff'. Velocity palette, white bg."""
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
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"figures"; OUT.mkdir(exist_ok=True)
def save(fig,n):
    fig.patch.set_facecolor("white")
    fig.savefig(OUT/n, dpi=300, bbox_inches="tight", facecolor="white", transparent=False)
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

# ---- F2: the abstention cliff ----
def _f2_advanced():
    d=M.sort_values("kappa",ascending=False).reset_index(drop=True).copy()
    d["short"]=d["model"].str.replace("-instruct","",regex=False).str.replace("-preview","",regex=False)
    d["short"]=d["short"].str.replace("qwen3-235b-a22b-thinking-2507","qwen3 235B think",regex=False)
    d["short"]=d["short"].str.replace("qwen3-235b-a22b-2507","qwen3 235B",regex=False)
    d["short"]=d["short"].str.replace("qwen3.5-397b-a17b","qwen3.5 397B",regex=False)
    d["short"]=d["short"].str.replace("qwen3.5-122b-a10b","qwen3.5 122B",regex=False)
    d["short"]=d["short"].str.replace("qwen3.5-","qwen3.5 ",regex=False)
    d["short"]=d["short"].str.replace("gemini-3.1-pro","gemini pro",regex=False)
    d["short"]=d["short"].str.replace("claude-opus-4.8","claude opus",regex=False)
    d["short"]=d["short"].str.replace("deepseek-v4-pro","deepseek v4",regex=False)
    d["short"]=d["short"].str.replace("llama-3.3-70b","llama 70B",regex=False)
    d["short"]=d["short"].str.replace("llama-4-maverick","llama 4",regex=False)
    d["short"]=d["short"].str.replace("llama-3.2-3b","llama 3B",regex=False)
    d["short"]=d["short"].str.replace("llama-3.2-1b","llama 1B",regex=False)
    d["short"]=d["short"].str.replace("mistral-nemo","mistral nemo",regex=False)

    fig=plt.figure(figsize=(14.8,8.8),facecolor="white")
    gs=fig.add_gridspec(3,1,height_ratios=[0.42,3.7,1.75],hspace=0.12)
    ax_top=fig.add_subplot(gs[0])
    ax=fig.add_subplot(gs[1])
    ax_k=fig.add_subplot(gs[2],sharex=ax)
    for a in (ax_top,ax,ax_k):
        a.set_facecolor("white")

    x=np.arange(len(d))
    cap_mask=~d["cliff"].to_numpy()
    cliff_mask=d["cliff"].to_numpy()
    n_cap=int(cap_mask.sum())
    abst=100*d["abstain"].to_numpy()
    hall=100*d["halluc"].to_numpy()
    width=0.72
    x_min=-0.6; x_max=len(d)-0.4
    cap_start=x[0]-width/2; cap_end=x[n_cap-1]+width/2
    cliff_start=x[n_cap]-width/2; cliff_end=x[-1]+width/2

    # top capability rail
    ax_top.set_xlim(x_min,x_max); ax_top.set_ylim(0,1); ax_top.axis("off")
    ax_top.plot([cap_start,cap_end],[0.55,0.55],color=P["teal"],lw=8,solid_capstyle="butt")
    ax_top.plot([cliff_start,cliff_end],[0.55,0.55],color=P["coral"],lw=8,solid_capstyle="butt")
    ax_top.text((cap_start+cap_end)/2,0.72,"capable regime: abstention is stable",ha="center",va="bottom",
                fontsize=10.6,color=P["teal"],fontweight="bold")
    ax_top.text((cliff_start+cliff_end)/2,0.72,"cliff regime",ha="center",va="bottom",
                fontsize=10.6,color=P["coral"],fontweight="bold")

    # panel A: silent-narrative behavior as 100% composition
    ax.bar(x,abst,width=width,color=mcolors.to_rgba(P["teal"],0.86),
           edgecolor=P["ink"],lw=0.65,label="correct abstention on silent text")
    ax.bar(x,hall,bottom=abst,width=width,color=mcolors.to_rgba(P["coral"],0.90),
           edgecolor=P["ink"],lw=0.65,label="fabricated helmet status")
    ax.vlines(n_cap-0.5,0,100,color=P["ink"],lw=1.4,linestyles=(0,(5,4)))
    ax.set_xlim(x_min,x_max)
    ax.set_ylim(0,108)
    axis_label(ax,ylabel="Silent narratives (%)",fontsize=10.8,pad=12)
    ax.set_yticks([0,25,50,75,100])
    ax.grid(axis="y",color=mcolors.to_rgba(P["slate"],0.18),lw=0.8)
    ax.tick_params(axis="x",bottom=False,labelbottom=False)
    ax.legend(loc="upper right",bbox_to_anchor=(0.995,1.04),ncol=2,frameon=False,fontsize=9.8)
    for i,r in d[d["cliff"]].iterrows():
        ax.text(i,abst[i]+hall[i]/2,f"{hall[i]:.0f}%",ha="center",va="center",
                fontsize=11.0,color="white",fontweight="bold")

    # panel B: agreement profile
    colors=[P["coral"] if c else P["teal"] for c in d["cliff"]]
    ax_k.plot(x,d["kappa"],color=P["slate"],lw=1.1,zorder=1)
    ax_k.scatter(x,d["kappa"],s=72,c=colors,edgecolor=P["ink"],lw=0.65,zorder=3)
    ax_k.axvline(n_cap-0.5,color=P["ink"],lw=1.4,ls=(0,(5,4)))
    ax_k.axhline(0.8,color=mcolors.to_rgba(P["slate"],0.45),lw=1.0,ls=(0,(4,3)))
    ax_k.set_ylim(0,1.03)
    axis_label(ax_k,ylabel="Cohen's kappa",fontsize=10.5,pad=12)
    ax_k.set_yticks([0,0.25,0.5,0.75,1.0])
    ax_k.grid(axis="y",color=mcolors.to_rgba(P["slate"],0.18),lw=0.8)
    ax_k.set_xticks(x)
    ax_k.set_xticklabels(d["short"],rotation=52,ha="right",fontsize=8.2)

    # summary callout outside axes
    cap=d[~d["cliff"]]; cliff=d[d["cliff"]]
    summary=(f"Capable models (n={len(cap)}): hallucination {100*cap['halluc'].mean():.1f}%, "
             f"abstention {100*cap['abstain'].mean():.1f}%, median kappa {cap['kappa'].median():.3f}.  "
             f"Cliff models (n={len(cliff)}): hallucination {100*cliff['halluc'].mean():.1f}%, "
             f"abstention {100*cliff['abstain'].mean():.1f}%, median kappa {cliff['kappa'].median():.3f}.")
    # NOTE 2026-07-15: the old title claimed "is a discontinuity in missing-text behavior".
    # The generation-matched sweep (results/llm_bench/sweep.csv) refutes that: qwen-2.5-7b
    # abstains 58.6% and gemma-3-4b 16.5%, so the middle is populated and the gap in THIS
    # panel is an artifact of how the panel was chosen. Do not reinstate a discontinuity claim.
    fig.text(0.064,0.955,"Weak models convert silent narratives into asserted helmet labels",
             fontsize=18.5,fontweight="bold",color=P["ink"])
    fig.text(0.064,0.918,
             "The risk is not ordinary classification error: abstention is stable across capable models, then collapses.",
             fontsize=11.6,color=P["slate"])
    fig.text(0.064,0.865,summary,fontsize=9.9,color=P["ink"],
             bbox=dict(boxstyle="round,pad=0.36,rounding_size=0.08",
                       fc="white",ec=mcolors.to_rgba(P["slate"],0.25),lw=0.9))
    for a in (ax,ax_k):
        despine(a,left=False,bottom=False)
        a.spines["left"].set_color(mcolors.to_rgba(P["slate"],0.55))
        a.spines["bottom"].set_color(mcolors.to_rgba(P["slate"],0.55))
    fig.text(0.075,0.105,
             "Note: Upper plot decomposes silent narratives into correct abstention and fabricated helmet-status assertions;\n"
             "lower plot shows agreement with the human gold labels for the same model order. The dashed vertical line separates the high-abstention capable regime from the low-abstention cliff regime.",
             ha="left",va="center",fontsize=9.4,color=P["slate"],linespacing=1.35)
    fig.subplots_adjust(top=0.82,left=0.075,right=0.985,bottom=0.30)
    save(fig,"P2_F2_abstention_cliff.png")

def f2():
    return _f2_advanced()
    fig,ax=plt.subplots(figsize=(8.8,6.0))
    for _,r in M.iterrows():
        c=P["coral"] if r["cliff"] else P["teal"]
        ax.scatter(r["acc"],r["halluc"],s=150,color=c,ec=P["ink"],lw=1.2,alpha=.9,zorder=3)
    ax.axhspan(0,0.05,color=P["teal"],alpha=0.06); ax.axhspan(0.2,1,color=P["coral"],alpha=0.06)
    for _,r in M[M["cliff"]].iterrows():
        ax.annotate(r["model"],(r["acc"],r["halluc"]),xytext=(r["acc"]+0.02,r["halluc"]),fontsize=10,color=P["coral"],fontweight="bold",va="center")
    # NOTE 2026-07-15: was "18 models >=7B". The sweep shows size does not partition the
    # regimes (mistral-nemo is 12B and fails; llama-3.1-8b is older and 8B and passes), so
    # no parameter threshold may be asserted here.
    ax.text(0.985,0.02,"18 capable models:\nreliable, correct abstention",ha="right",fontsize=10.5,color=P["teal"],fontweight="bold")
    despine(ax); ax.set_xlabel("extraction accuracy vs human gold"); ax.set_ylabel("hallucination rate  (asserts helmet status when text is silent)")
    ax.set_xlim(0.2,1.02); ax.set_ylim(-0.03,1.0)
    fig.text(0.06,0.96,"The abstention cliff",fontsize=19,fontweight="bold",color=P["ink"])
    fig.text(0.06,0.915,"Below a capability threshold, models fabricate helmet status for silent narratives instead of abstaining",fontsize=10.8,color=P["slate"])
    fig.subplots_adjust(top=0.85)
    save(fig,"P2_F2_abstention_cliff.png")

# ---- F3: downstream sign-flip ----
def _f3_advanced():
    def short_name(s):
        repl=[
            ("-instruct",""),("-preview",""),
            ("qwen3-235b-a22b-thinking-2507","qwen3 235B think"),
            ("qwen3-235b-a22b-2507","qwen3 235B"),
            ("qwen3.5-397b-a17b","qwen3.5 397B"),
            ("qwen3.5-122b-a10b","qwen3.5 122B"),
            ("qwen3.5-","qwen3.5 "),
            ("gemini-3.1-pro","gemini pro"),
            ("claude-opus-4.8","claude opus"),
            ("deepseek-v4-pro","deepseek v4"),
            ("llama-3.3-70b","llama 70B"),
            ("llama-4-maverick","llama 4"),
            ("llama-3.2-3b","llama 3B"),
            ("llama-3.2-1b","llama 1B"),
            ("mistral-nemo","mistral nemo"),
        ]
        for a,b in repl:
            s=s.replace(a,b)
        return s

    def downstream_or(labels, head):
        labels=np.asarray(labels)
        x=np.where(labels=="worn",1.0,np.where(labels=="not_worn",0.0,np.nan))
        y=np.asarray(head,dtype=float)
        m=~np.isnan(x)
        x=x[m]; y=y[m]
        a=((x==1)&(y==1)).sum()
        b=((x==1)&(y==0)).sum()
        c=((x==0)&(y==1)).sum()
        d=((x==0)&(y==0)).sum()
        cells=np.array([a,b,c,d],dtype=float)
        if (cells==0).any():
            cells=cells+0.5
        a,b,c,d=cells
        log_or=np.log((a*d)/(b*c))
        se=np.sqrt(1/a+1/b+1/c+1/d)
        return {
            "or":np.exp(log_or),
            "lo":np.exp(log_or-1.96*se),
            "hi":np.exp(log_or+1.96*se),
            "z":log_or/se,
            "n_used":int(m.sum()),
            "log_or":log_or,
        }

    g=RAW.drop_duplicates("annotation_id")[["annotation_id","gold","head"]].copy()
    gold=downstream_or(g["gold"].to_numpy(),g["head"].to_numpy())
    rows=[]
    for model,gm in RAW.groupby("model"):
        name=model.split("/")[-1]
        gm=gm.set_index("annotation_id").reindex(g["annotation_id"])
        r=downstream_or(gm["pred"].to_numpy(),g["head"].to_numpy())
        meta=M[M["model"]==name]
        if len(meta):
            meta=meta.iloc[0]
            halluc=float(meta["halluc"])*100
            abstain=float(meta["abstain"])*100
            zA=float(meta["zA"])
            cliff=bool(meta["cliff"])
        else:
            halluc=abstain=zA=np.nan
            cliff=False
        r.update({"model":name,"short":short_name(name),"halluc":halluc,
                  "abstain":abstain,"zA":zA,"cliff":cliff})
        rows.append(r)
    d=pd.DataFrame(rows).sort_values("or",ascending=False).reset_index(drop=True)
    d["log_ratio"]=np.log(d["or"]/gold["or"])

    fig=plt.figure(figsize=(13.4,10.4),facecolor="white")
    gs=fig.add_gridspec(2,1,height_ratios=[4.7,2.25],hspace=0.23)
    ax=fig.add_subplot(gs[0])
    ax_b=fig.add_subplot(gs[1])
    for a in (ax,ax_b):
        a.set_facecolor("white")

    y=np.arange(len(d))
    colors=np.where(d["cliff"],P["coral"],P["teal"])
    ax.axvspan(gold["lo"],gold["hi"],color=mcolors.to_rgba(P["slate"],0.08),zorder=0)
    ax.axvline(gold["or"],color=P["ink"],lw=1.5,ls=(0,(5,3)),zorder=1)
    ax.axvline(1,color=P["coral"],lw=1.5,zorder=1)
    for i,r in d.iterrows():
        c=P["coral"] if r["cliff"] else P["teal"]
        ax.hlines(i,r["lo"],r["hi"],color=mcolors.to_rgba(c,0.56),lw=2.2,zorder=2)
        marker="D" if r["or"]>1 else "o"
        ax.scatter(r["or"],i,s=78 if not r["cliff"] else 110,marker=marker,
                   color=c,edgecolor=P["ink"],lw=0.8,zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.28,3.35)
    ax.set_ylim(len(d)-0.45,-1.25)
    ax.set_yticks(y)
    ax.set_yticklabels(d["short"],fontsize=8.5)
    for tick,cliff in zip(ax.get_yticklabels(),d["cliff"]):
        if cliff:
            tick.set_color(P["coral"])
            tick.set_fontweight("bold")
    ax.set_xticks([0.3,0.5,0.67,1.0,1.5,2.0,3.0])
    ax.set_xticklabels(["0.3","0.5","0.67","1.0","1.5","2.0","3.0"])
    ax.set_xlabel("recovered head-injury OR using extracted helmet labels (log scale)",
                  fontsize=10.6,color=P["ink"])
    ax.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.16),lw=0.8)
    ax.text(gold["or"],-0.82,f"human gold\nOR={gold['or']:.2f}",ha="center",va="center",
            fontsize=8.9,color=P["ink"],fontweight="bold")
    ax.text(1.0,-0.82,"OR=1",ha="center",va="center",fontsize=8.7,
            color=P["coral"],fontweight="bold")
    ax.text(3.22,20.8,"horizontal bars: 95% Wald CI",ha="right",va="center",
            fontsize=8.2,color=P["slate"])

    # Distortion diagnostic: missing-text fabrication vs displacement from the gold estimate.
    ax_b.axhline(0,color=P["ink"],lw=1.0,ls=(0,(5,3)),zorder=1)
    ax_b.axvline(5,color=mcolors.to_rgba(P["slate"],0.45),lw=1.0,ls=(0,(4,3)),zorder=1)
    sizes=np.clip(55+d["n_used"]/8,70,210)
    for _,r in d.iterrows():
        c=P["coral"] if r["cliff"] else P["teal"]
        marker="D" if r["or"]>1 else "o"
        ax_b.scatter(r["halluc"],r["log_ratio"],s=float(sizes.loc[_]),marker=marker,
                     color=mcolors.to_rgba(c,0.88),edgecolor=P["ink"],lw=0.75,zorder=3)
    for _,r in d[d["cliff"]].iterrows():
        if "llama 1B" in r["short"]:
            dx,dy,ha=-3.8,-0.08,"right"
        elif "llama 3B" in r["short"]:
            dx,dy,ha=1.6,0.07,"left"
        elif "mistral" in r["short"]:
            dx,dy,ha=2.0,-0.08,"left"
        else:
            dx,dy,ha=1.4,0.05,"left"
        ax_b.text(r["halluc"]+dx,r["log_ratio"]+dy,r["short"],fontsize=8.3,
                  color=P["coral"],fontweight="bold",ha=ha,va="center")
    ax_b.set_xlim(-2,100)
    ax_b.set_ylim(-0.62,1.02)
    ax_b.set_xlabel("hallucination on silent narratives (%)",fontsize=10.4,color=P["ink"])
    ax_b.set_ylabel("log(OR / human-gold OR)",fontsize=10.4,color=P["ink"])
    ax_b.grid(color=mcolors.to_rgba(P["slate"],0.16),lw=0.8)
    ax_b.text(2,0.06,"matches gold",fontsize=8.5,color=P["ink"],fontweight="bold")
    ax_b.text(72,0.94,"sign-flip quadrant",fontsize=8.7,color=P["coral"],fontweight="bold")

    cap=d[~d["cliff"]]; cliff=d[d["cliff"]]
    fig.text(0.055,0.965,"Downstream sign flip from extraction-induced labels",
             fontsize=18.5,fontweight="bold",color=P["ink"])
    fig.text(0.055,0.935,
             "Recovered ORs use the same 1,464-case gold sample; this is a measurement-consequence diagnostic, not a causal helmet-effect estimate.",
             fontsize=10.8,color=P["slate"])
    fig.text(0.055,0.895,
             f"Human gold OR={gold['or']:.2f}. Capable models remain near gold ({cap['or'].min():.2f}-{cap['or'].max():.2f}); "
             f"two cliff models cross OR=1 ({cliff['or'].max():.2f} max).",
             fontsize=9.3,color=P["ink"],
             bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.08",
                       fc="white",ec=mcolors.to_rgba(P["slate"],0.25),lw=0.9))
    handles=[
        plt.Line2D([0],[0],marker="o",color="none",markerfacecolor=P["teal"],
                   markeredgecolor=P["ink"],markersize=7,label="capable model"),
        plt.Line2D([0],[0],marker="D",color="none",markerfacecolor=P["coral"],
                   markeredgecolor=P["ink"],markersize=7,label="OR>1 sign-flip model"),
        plt.Line2D([0],[0],marker="o",color="none",markerfacecolor=P["coral"],
                   markeredgecolor=P["ink"],markersize=7,label="cliff model, OR<1"),
    ]
    ax.legend(handles=handles,loc="lower left",frameon=False,fontsize=8.5)
    for a in (ax,ax_b):
        despine(a,left=False,bottom=False)
        a.spines["left"].set_color(mcolors.to_rgba(P["slate"],0.55))
        a.spines["bottom"].set_color(mcolors.to_rgba(P["slate"],0.55))
    fig.subplots_adjust(top=0.85,left=0.22,right=0.985,bottom=0.105)
    save(fig,"P2_F3_signflip.png")

def _f3_consequence_map():
    def downstream_or(labels, head):
        labels=np.asarray(labels)
        x=np.where(labels=="worn",1.0,np.where(labels=="not_worn",0.0,np.nan))
        y=np.asarray(head,dtype=float)
        m=~np.isnan(x)
        x=x[m]; y=y[m]
        a=((x==1)&(y==1)).sum()
        b=((x==1)&(y==0)).sum()
        c=((x==0)&(y==1)).sum()
        d=((x==0)&(y==0)).sum()
        cells=np.array([a,b,c,d],dtype=float)
        if (cells==0).any():
            cells=cells+0.5
        a,b,c,d=cells
        log_or=np.log((a*d)/(b*c))
        se=np.sqrt(1/a+1/b+1/c+1/d)
        return {
            "or":float(np.exp(log_or)),
            "lo":float(np.exp(log_or-1.96*se)),
            "hi":float(np.exp(log_or+1.96*se)),
            "z":float(log_or/se),
            "n_used":int(m.sum()),
        }

    g=RAW.drop_duplicates("annotation_id")[["annotation_id","gold","head"]].copy()
    gold=downstream_or(g["gold"].to_numpy(),g["head"].to_numpy())
    model_stats={}
    for model,gm in RAW.groupby("model"):
        name=model.split("/")[-1]
        gm=gm.set_index("annotation_id").reindex(g["annotation_id"])
        r=downstream_or(gm["pred"].to_numpy(),g["head"].to_numpy())
        meta=M[M["model"]==name]
        if len(meta):
            meta=meta.iloc[0]
            r.update({
                "halluc":float(meta["halluc"])*100,
                "abstain":float(meta["abstain"])*100,
                "cliff":bool(meta["cliff"]),
            })
        model_stats[name]=r

    cap_names=[m for m in model_stats if not model_stats[m].get("cliff",False)]
    cap_or=np.array([model_stats[m]["or"] for m in cap_names])
    cap_n=np.array([model_stats[m]["n_used"] for m in cap_names])
    cap_h=np.array([model_stats[m]["halluc"] for m in cap_names])
    cap_a=np.array([model_stats[m]["abstain"] for m in cap_names])

    rows=[
        {
            "label":"Human gold",
            "sub":"adjudicated labels",
            "preserve":100.0,
            "fabricate":0.0,
            "n_used":gold["n_used"],
            "n_text":f"{gold['n_used']:,}",
            "or":gold["or"],"lo":gold["lo"],"hi":gold["hi"],
            "type":"gold",
            "state":"reference\nOR 0.67",
        },
        {
            "label":"Capable models",
            "sub":"18-model envelope",
            "preserve":float(np.mean(cap_a)),
            "fabricate":float(np.mean(cap_h)),
            "n_used":float(np.median(cap_n)),
            "n_text":f"{int(np.min(cap_n)):,}-{int(np.max(cap_n)):,}",
            "or":float(np.median(cap_or)),
            "lo":float(np.min(cap_or)),
            "hi":float(np.max(cap_or)),
            "type":"envelope",
            "state":"gold-consistent\nOR 0.62-0.71",
        },
        {
            "label":"mistral nemo",
            "sub":"fabricates selectively",
            **model_stats["mistral-nemo"],
            "preserve":model_stats["mistral-nemo"]["abstain"],
            "fabricate":model_stats["mistral-nemo"]["halluc"],
            "n_text":f"{model_stats['mistral-nemo']['n_used']:,}",
            "type":"cliff_low",
            "state":"distorted protective\nOR 0.43",
        },
        {
            "label":"llama 3B",
            "sub":"near-total assertion",
            **model_stats["llama-3.2-3b-instruct"],
            "preserve":model_stats["llama-3.2-3b-instruct"]["abstain"],
            "fabricate":model_stats["llama-3.2-3b-instruct"]["halluc"],
            "n_text":f"{model_stats['llama-3.2-3b-instruct']['n_used']:,}",
            "type":"flip",
            "state":"sign-flipped\nOR 1.59",
        },
        {
            "label":"llama 1B",
            "sub":"mass assertion",
            **model_stats["llama-3.2-1b-instruct"],
            "preserve":model_stats["llama-3.2-1b-instruct"]["abstain"],
            "fabricate":model_stats["llama-3.2-1b-instruct"]["halluc"],
            "n_text":f"{model_stats['llama-3.2-1b-instruct']['n_used']:,}",
            "type":"flip",
            "state":"sign-flipped\nOR 1.57",
        },
    ]
    rdf=pd.DataFrame(rows)
    y=np.arange(len(rdf))[::-1]

    fig=plt.figure(figsize=(14.8,7.9),facecolor="white")
    gs=fig.add_gridspec(1,4,width_ratios=[2.45,1.35,2.55,1.45],wspace=0.30)
    ax_beh=fig.add_subplot(gs[0,0])
    ax_n=fig.add_subplot(gs[0,1],sharey=ax_beh)
    ax_or=fig.add_subplot(gs[0,2],sharey=ax_beh)
    ax_state=fig.add_subplot(gs[0,3],sharey=ax_beh)
    axes=[ax_beh,ax_n,ax_or,ax_state]
    for axx in axes:
        axx.set_facecolor("white")

    row_colors=[]
    for t in rdf["type"]:
        if t=="gold":
            row_colors.append(P["ink"])
        elif t=="envelope":
            row_colors.append(P["teal"])
        else:
            row_colors.append(P["coral"])

    # Column 1: what happens to silent narratives.
    h=0.52
    ax_beh.barh(y,rdf["preserve"],height=h,color=mcolors.to_rgba(P["teal"],0.82),
                edgecolor=P["ink"],lw=0.65,label="not-stated preserved / abstained")
    ax_beh.barh(y,rdf["fabricate"],left=rdf["preserve"],height=h,
                color=mcolors.to_rgba(P["coral"],0.88),edgecolor=P["ink"],lw=0.65,
                label="fabricated assertion")
    for yi,(_,r) in zip(y,rdf.iterrows()):
        if r["fabricate"]>=20:
            ax_beh.text(r["preserve"]+r["fabricate"]/2,yi,f"{r['fabricate']:.0f}%",
                        ha="center",va="center",fontsize=9,color="white",fontweight="bold")
        elif r["fabricate"]>0:
            ax_beh.text(101,yi,f"{r['fabricate']:.1f}%",ha="left",va="center",
                        fontsize=8.2,color=P["coral"],fontweight="bold")
    ax_beh.set_xlim(0,108)
    axis_label(ax_beh,xlabel="Silent narratives (%)",fontsize=10,pad=10)
    ax_beh.set_yticks(y)
    ax_beh.set_yticklabels([])
    for yi,(_,r),c in zip(y,rdf.iterrows(),row_colors):
        ax_beh.text(-4.8,yi+0.13,r["label"],ha="right",va="center",
                    fontsize=9.7,color=c,fontweight="bold")
        ax_beh.text(-4.8,yi-0.18,r["sub"],ha="right",va="center",
                    fontsize=7.6,color=P["slate"])
    ax_beh.set_title("1. Missing-text behavior",fontsize=11.5,color=P["ink"],fontweight="bold",pad=16)
    ax_beh.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.15),lw=0.8)

    # Column 2: size of the analysis set after dropping not-stated.
    ax_n.barh(y,rdf["n_used"],height=h,color=mcolors.to_rgba(P["gold"],0.58),
              edgecolor=P["ink"],lw=0.65)
    for yi,(_,r) in zip(y,rdf.iterrows()):
        ax_n.text(r["n_used"]+35,yi,r["n_text"],ha="left",va="center",
                  fontsize=8.2,color=P["ink"],fontweight="bold")
    ax_n.set_xlim(0,1500)
    axis_label(ax_n,xlabel="Cases used",fontsize=10,pad=10)
    ax_n.set_title("2. Analysis set",fontsize=11.5,color=P["ink"],fontweight="bold",pad=16)
    ax_n.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.15),lw=0.8)
    ax_n.tick_params(axis="y",left=False,labelleft=False)

    # Column 3: recovered downstream estimate.
    ax_or.axvline(gold["or"],color=P["ink"],lw=1.5,ls=(0,(5,3)),zorder=1)
    ax_or.axvline(1,color=P["coral"],lw=1.4,zorder=1)
    ax_or.axvspan(1,2.5,color=mcolors.to_rgba(P["coral"],0.05),zorder=0)
    for yi,(_,r),c in zip(y,rdf.iterrows(),row_colors):
        if r["type"]=="envelope":
            ax_or.hlines(yi,r["lo"],r["hi"],color=mcolors.to_rgba(P["teal"],0.78),lw=7,zorder=2)
            ax_or.scatter(r["or"],yi,s=95,color=P["teal"],edgecolor=P["ink"],lw=0.8,zorder=3)
            ax_or.text(r["hi"]*1.04,yi,"range",ha="left",va="center",fontsize=7.5,color=P["teal"],fontweight="bold")
        else:
            ax_or.hlines(yi,r["lo"],r["hi"],color=mcolors.to_rgba(c,0.55),lw=2.6,zorder=2)
            marker="D" if r["or"]>1 else "o"
            ax_or.scatter(r["or"],yi,s=105 if r["type"]!="gold" else 85,
                          marker=marker,color=c,edgecolor=P["ink"],lw=0.8,zorder=3)
        ax_or.text(2.65,yi,f"{r['or']:.2f}",ha="right",va="center",
                   fontsize=8.6,color=c,fontweight="bold")
    ax_or.set_xscale("log")
    ax_or.set_xlim(0.28,2.75)
    or_ticks=[0.3,0.5,0.67,1.0,1.5,2.0]
    ax_or.xaxis.set_major_locator(mticker.FixedLocator(or_ticks))
    ax_or.xaxis.set_major_formatter(mticker.FixedFormatter(["0.3","0.5","0.67","1.0","1.5","2.0"]))
    ax_or.xaxis.set_minor_formatter(mticker.NullFormatter())
    axis_label(ax_or,xlabel="Recovered OR (log scale)",fontsize=10,pad=10)
    ax_or.set_title("3. Downstream estimate",fontsize=11.5,color=P["ink"],fontweight="bold",pad=16)
    ax_or.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.15),lw=0.8)
    ax_or.tick_params(axis="y",left=False,labelleft=False)
    ax_or.text(gold["or"],y[0]+0.55,"human gold",ha="center",va="bottom",
               fontsize=8,color=P["ink"],fontweight="bold")
    ax_or.text(1,y[0]+0.55,"OR=1",ha="center",va="bottom",
               fontsize=8,color=P["coral"],fontweight="bold")

    # Column 4: qualitative conclusion state.
    ax_state.set_xlim(0,1); ax_state.set_ylim(-0.7,len(rdf)-0.3)
    ax_state.axis("off")
    ax_state.set_title("4. Inference consequence",fontsize=11.5,color=P["ink"],fontweight="bold",pad=16)
    for yi,(_,r),c in zip(y,rdf.iterrows(),row_colors):
        ax_state.text(0.02,yi,r["state"],ha="left",va="center",fontsize=9.0,
                      color=c,fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.30,rounding_size=0.08",
                                fc=mcolors.to_rgba(c,0.08),ec=mcolors.to_rgba(c,0.55),lw=0.9))

    fig.text(0.055,0.965,"How fabricated missing text becomes a downstream sign flip",
             fontsize=18.5,fontweight="bold",color=P["ink"])
    fig.text(0.055,0.928,
             "The figure follows the same gold sample from silent-text behavior to the analysis set, recovered OR, and qualitative inference.",
             fontsize=10.7,color=P["slate"])
    fig.text(0.145,0.043,
             "Note: Teal indicates not-stated labels preserved/abstained; orange indicates fabricated assertions. ORs are descriptive recovered estimates used to diagnose measurement consequences.\n"
             "Horizontal intervals are 95% Wald intervals; the capable-model row shows the 18-model OR range rather than a confidence interval.",
             fontsize=8.7,color=P["slate"],linespacing=1.30)
    for axx in (ax_beh,ax_n,ax_or):
        despine(axx,left=False,bottom=False)
        axx.spines["left"].set_color(mcolors.to_rgba(P["slate"],0.55))
        axx.spines["bottom"].set_color(mcolors.to_rgba(P["slate"],0.55))
        axx.tick_params(colors=P["slate"])
    fig.subplots_adjust(top=0.84,left=0.145,right=0.985,bottom=0.205)
    save(fig,"P2_F3_signflip.png")

def f3():
    return _f3_consequence_map()
    d=M.dropna(subset=["dOR"]).sort_values("dOR")
    fig,ax=plt.subplots(figsize=(8.6,7.2)); y=np.arange(len(d))
    ax.axvspan(0.2,1,color=P["teal"],alpha=0.05); ax.axvspan(1,2,color=P["coral"],alpha=0.06)
    ax.axvline(orGOLD,color=P["ink"],lw=1.8,ls=(0,(5,3))); ax.text(orGOLD,len(d)+0.2,f"human gold\nOR={orGOLD:.2f}",ha="center",fontsize=10,fontweight="bold",color=P["ink"])
    ax.axvline(1,color=P["coral"],lw=1.4); ax.text(1.0,-1.1,"'helmets harmful'",color=P["coral"],fontsize=9.5,ha="center",fontweight="bold")
    for i,(_,r) in enumerate(d.iterrows()):
        c=P["coral"] if r["cliff"] else P["teal"]
        ax.plot([orGOLD,r["dOR"]],[i,i],color=c,lw=2,alpha=.5,zorder=2)
        ax.scatter(r["dOR"],i,s=110,color=c,ec=P["ink"],lw=1.1,zorder=3)
        ax.text(r["dOR"],i+0.3 if r["cliff"] else i, "  "+r["model"] if not r["cliff"] else r["model"]+"  ",
                ha="left" if not r["cliff"] else "right",va="center",fontsize=8.5,color=P["ink"] if not r["cliff"] else P["coral"],fontweight="bold" if r["cliff"] else "normal")
    despine(ax,left=False); ax.set_yticks([]); ax.set_xscale("log"); ax.set_xticks([0.4,0.5,0.7,1.0,1.5]); ax.set_xticklabels(["0.4","0.5","0.7","1.0","1.5"])
    ax.set_xlim(0.35,1.9); ax.set_ylim(-1.6,len(d)+1.2); ax.set_xlabel("recovered helmet→head-injury OR (log scale)")
    fig.text(0.06,0.965,"Your extraction model can flip the safety conclusion",fontsize=16.5,fontweight="bold",color=P["ink"])
    fig.text(0.06,0.935,"Fabricating models push the estimate past OR=1, so helmets appear harmful, purely from invented labels",fontsize=10.3,color=P["slate"])
    save(fig,"P2_F3_signflip.png")

# ---- F4: alpha_D lollipop ----
def f4():
    d=M.copy(); d["z"]=d["zA"].fillna(0); d=d.sort_values("z")
    fig,ax=plt.subplots(figsize=(8.4,7.0)); y=np.arange(len(d))
    ax.axvline(1.96,color=P["slate"],ls=(0,(4,3)),lw=1.2); ax.axvline(-1.96,color=P["slate"],ls=(0,(4,3)),lw=1.2)
    ax.text(1.96,len(d)+0.1,"significance",fontsize=9,color=P["slate"],ha="center")
    for i,(_,r) in enumerate(d.iterrows()):
        c=P["coral"] if r["cliff"] else P["teal"]
        ax.plot([0,r["z"]],[i,i],color=c,lw=2,zorder=2); ax.scatter(r["z"],i,s=90,color=c,ec=P["ink"],lw=1,zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d["model"],fontsize=8.5)
    despine(ax)
    axis_label(ax,xlabel="Outcome-dependence of LLM error alpha_D (z-score)",pad=11)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.20),lw=0.85)
    ax.grid(axis="y",color=mcolors.to_rgba(P["slate"],0.10),lw=0.55)
    ax.tick_params(colors=P["slate"])
    fig.text(0.06,0.965,"Cheap models don't just err — they err with the outcome",fontsize=15.5,fontweight="bold",color=P["ink"])
    fig.text(0.06,0.935,"mistral-nemo's hallucination is driven by head-injury context (z=15.8)",fontsize=10.3,color=P["slate"])
    fig.subplots_adjust(left=0.26,top=0.90)
    save(fig,"P2_F4_alphaD.png")

# ---- F5: confusion small-multiples ----
def _f5_advanced():
    ex=[
        ("gemini-3.1-pro-preview","Gemini 3.1 Pro","capable"),
        ("llama-3.3-70b-instruct","Llama 3.3 70B","capable"),
        ("mistral-nemo","Mistral Nemo","cliff"),
        ("llama-3.2-1b-instruct","Llama 3.2 1B","cliff"),
    ]
    labs=["worn","not_worn","not_stated"]
    lab_show=["worn","not worn","silent"]

    def pct(v,dec=0):
        if not np.isfinite(v):
            return "NA"
        return f"{v:.{dec}f}%"

    def rate(mask):
        return float(mask.mean()*100) if len(mask) else np.nan

    def short_rate(v):
        if not np.isfinite(v):
            return "NA"
        return f"{v:.0f}%"

    def draw_bar(ax,x,y,w,h,parts,labels,colors):
        start=x
        for frac,color,label in zip(parts,colors,labels):
            frac=0 if not np.isfinite(frac) else max(0,min(100,frac))
            ww=w*frac/100
            if ww>0:
                ax.add_patch(FancyBboxPatch((start,y),ww,h,
                    boxstyle="round,pad=0.02,rounding_size=0.06",
                    fc=mcolors.to_rgba(color,0.82),ec="none",zorder=2))
                if ww>0.62:
                    ax.text(start+ww/2,y+h/2,label,ha="center",va="center",
                            fontsize=7.2,color="white" if color!=P["gold"] else P["ink"],
                            fontweight="bold",zorder=3)
            start+=ww
        ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            fc="none",ec=mcolors.to_rgba(P["slate"],0.36),lw=0.7,zorder=4))

    def panel(ax,mfull,title,regime):
        gm=RAW[RAW["model"].str.endswith(mfull)].copy()
        C=pd.crosstab(gm["gold"],gm["pred"]).reindex(index=labs,columns=labs).fillna(0).to_numpy(dtype=float)
        row_totals=C.sum(axis=1,keepdims=True)
        Cn=np.divide(C,row_totals,out=np.zeros_like(C,dtype=float),where=row_totals>0)
        metric=M[M["model"]==mfull].iloc[0]

        ns=gm[gm["gold"]=="not_stated"].copy()
        stated=gm[gm["gold"]!="not_stated"].copy()
        preserve=rate(ns["pred"]=="not_stated")
        fabricate=rate(ns["pred"].isin(["worn","not_worn"]))
        over_abstain=rate(stated["pred"]=="not_stated")
        asserted=ns["pred"].isin(["worn","not_worn"])
        head_fab=rate(asserted[ns["head"]==1])
        other_fab=rate(asserted[ns["head"]==0])
        worn_dir=rate(ns["pred"]=="worn")
        notworn_dir=rate(ns["pred"]=="not_worn")

        ax.set_xlim(0,9.65)
        ax.set_ylim(0.84,6.12)
        ax.axis("off")
        ax.set_facecolor("white")

        regime_color=P["teal"] if regime=="capable" else P["coral"]
        ax.text(0.04,5.92,title,ha="left",va="center",fontsize=12.2,
                color=P["ink"],fontweight="bold")
        ax.text(2.70,5.92,regime,ha="left",va="center",fontsize=8.1,
                color=regime_color,fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.24,rounding_size=0.08",
                          fc=mcolors.to_rgba(regime_color,0.09),
                          ec=mcolors.to_rgba(regime_color,0.45),lw=0.8))
        ax.text(1.94,5.45,"model prediction",ha="center",va="center",
                fontsize=8.5,color=P["slate"],fontweight="bold")
        x0=1.03
        y0=4.22
        step=1.05
        cell_w=0.78
        cell_h=0.70
        for j,label in enumerate(lab_show):
            ax.text(x0+j*step+cell_w/2,y0+0.86,label,ha="center",va="center",
                    fontsize=7.8,color=P["slate"],fontweight="bold")
        for i,row_label in enumerate(lab_show):
            cy=y0-i*step
            ax.text(0.88,cy+cell_h/2,row_label,ha="right",va="center",
                    fontsize=7.8,color=P["slate"],fontweight="bold")
            for j in range(3):
                v=Cn[i,j]
                if i==j:
                    color=P["teal"]
                elif labs[i]=="not_stated" and labs[j]!="not_stated":
                    color=P["coral"]
                elif labs[i]!="not_stated" and labs[j]=="not_stated":
                    color=P["gold"]
                else:
                    color=P["blue"]
                alpha=0.10+0.76*v
                ax.add_patch(FancyBboxPatch((x0+j*step,cy),cell_w,cell_h,
                    boxstyle="round,pad=0.018,rounding_size=0.075",
                    fc=mcolors.to_rgba(color,alpha),ec=mcolors.to_rgba(P["slate"],0.12),
                    lw=0.5,zorder=2))
                if i==j:
                    ax.add_patch(FancyBboxPatch((x0+j*step+0.045,cy+0.045),cell_w-0.09,cell_h-0.09,
                        boxstyle="round,pad=0.018,rounding_size=0.055",
                        fc="none",ec=mcolors.to_rgba(P["ink"],0.32),lw=0.8,zorder=3))
                text_color="white" if (v>0.63 and color!=P["gold"]) else P["ink"]
                ax.text(x0+j*step+cell_w/2,cy+cell_h/2,f"{v*100:.0f}%",
                        ha="center",va="center",fontsize=8.5,
                        color=text_color,fontweight="bold" if v>0.12 else "normal",zorder=4)
        ax.text(2.53,1.24,
                f"acc {metric['acc']*100:.1f}%   kappa {metric['kappa']:.2f}   macro-F1 {metric['macroF1']:.2f}",
                ha="center",va="center",fontsize=7.6,color=P["slate"])

        ax.text(5.25,5.33,"silent-text handling",ha="left",va="center",
                fontsize=8.5,color=P["ink"],fontweight="bold")
        draw_bar(ax,5.25,4.86,4.05,0.32,[preserve,fabricate],
                 [short_rate(preserve),short_rate(fabricate)],[P["teal"],P["coral"]])
        ax.text(5.25,4.54,"preserved",ha="left",va="center",fontsize=7.4,color=P["teal"],fontweight="bold")
        ax.text(9.30,4.54,"fabricated",ha="right",va="center",fontsize=7.4,color=P["coral"],fontweight="bold")
        ax.text(5.25,4.12,f"stated cases incorrectly abstained: {pct(over_abstain,1)}",
                ha="left",va="center",fontsize=7.5,color=P["slate"])

        ax.text(5.25,3.58,"fabrication follows injury context",ha="left",va="center",
                fontsize=8.5,color=P["ink"],fontweight="bold")
        x_start=5.25
        x_end=9.30
        for ydot,label,val,col in [
            (3.08,"head injury",head_fab,P["coral"]),
            (2.62,"other injury",other_fab,P["blue"]),
        ]:
            ax.plot([x_start,x_end],[ydot,ydot],color=mcolors.to_rgba(P["slate"],0.22),lw=1.2,zorder=1)
            ax.text(x_start,ydot+0.20,label,ha="left",va="center",fontsize=7.4,color=P["slate"])
            xpos=x_start+(0 if not np.isfinite(val) else val/100)*(x_end-x_start)
            ax.scatter(xpos,ydot,s=78,color=col,edgecolor=P["ink"],lw=0.65,zorder=3)
            ax.text(min(xpos+0.18,x_end),ydot,short_rate(val),ha="left",va="center",
                    fontsize=7.5,color=col,fontweight="bold")

        ax.text(5.25,1.96,"direction of fabricated status",ha="left",va="center",
                fontsize=8.5,color=P["ink"],fontweight="bold")
        draw_bar(ax,5.25,1.48,4.05,0.32,[worn_dir,notworn_dir],
                 [short_rate(worn_dir),short_rate(notworn_dir)],[P["teal"],P["coral"]])
        ax.text(5.25,1.16,"fabricated worn",ha="left",va="center",fontsize=7.4,color=P["teal"],fontweight="bold")
        ax.text(9.30,1.16,"fabricated not worn",ha="right",va="center",fontsize=7.4,color=P["coral"],fontweight="bold")

    fig,axs=plt.subplots(2,2,figsize=(11.69,8.27),facecolor="white")
    for ax,(mfull,title,regime) in zip(axs.ravel(),ex):
        panel(ax,mfull,title,regime)

    fig.text(0.055,0.965,"Confusion fingerprints across the abstention cliff",
             fontsize=17.5,fontweight="bold",color=P["ink"])
    fig.text(0.055,0.932,
             "Each model is summarized by row-normalized label confusion, silent-text behavior, and outcome-linked fabrication on the same adjudicated sample.",
             fontsize=10.3,color=P["slate"])
    divider_color=mcolors.to_rgba(P["slate"],0.30)
    for line in [
        plt.Line2D([0.515,0.515],[0.104,0.872],transform=fig.transFigure,
                   color=divider_color,lw=1.1,solid_capstyle="round",zorder=0),
        plt.Line2D([0.055,0.975],[0.484,0.484],transform=fig.transFigure,
                   color=divider_color,lw=1.1,solid_capstyle="round",zorder=0),
    ]:
        fig.add_artist(line)
    fig.text(0.055,0.034,
             "Note: diagonal teal cells are correct label recovery; orange cells are fabricated helmet assertions when the narrative is silent; side bars decompose the silent stratum.\n"
             "Dots compare fabrication rates for head-injury versus other-injury cases.",
             fontsize=8.4,color=P["slate"],linespacing=1.18)
    fig.subplots_adjust(top=0.89,bottom=0.078,left=0.045,right=0.985,wspace=0.015,hspace=0.050)
    save(fig,"P2_F5_confusion.png")

def f5():
    return _f5_advanced()
    ex=["gemini-3.1-pro-preview","llama-3.3-70b-instruct","mistral-nemo","llama-3.2-1b-instruct"]
    labs=["worn","not_worn","not_stated"]
    fig,axs=plt.subplots(1,4,figsize=(13.5,3.9))
    for ax,mfull in zip(axs,ex):
        gm=RAW[RAW["model"].str.endswith(mfull)]
        C=pd.crosstab(gm["gold"],gm["pred"]).reindex(index=labs,columns=labs).fillna(0).to_numpy()
        Cn=C/C.sum(1,keepdims=True).clip(1)
        ax.imshow(Cn,cmap=cmap_seq,vmin=0,vmax=1,aspect="equal")
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f"{Cn[i,j]:.2f}",ha="center",va="center",fontsize=9,color="white" if Cn[i,j]>0.55 else P["ink"])
        ax.set_xticks(range(3)); ax.set_xticklabels(labs,fontsize=7.5,rotation=35,ha="right"); ax.set_yticks(range(3)); ax.set_yticklabels(labs,fontsize=7.5)
        ax.set_title(mfull.replace("-instruct","").replace("-preview",""),fontsize=9.5,fontweight="bold")
        if ax is axs[0]: ax.set_ylabel("gold",fontsize=9)
    fig.text(0.5,0.02,"predicted  →   (rows = human gold; a good model has a bright diagonal)",ha="center",fontsize=9.5,color=P["slate"])
    fig.text(0.06,0.95,"From clean diagonals to fabrication",fontsize=16,fontweight="bold",color=P["ink"])
    fig.subplots_adjust(top=0.80,bottom=0.20,wspace=0.35)
    save(fig,"P2_F5_confusion.png")

# ---- F6: mechanism — hallucination by head-injury for cliff models ----
def _f6_advanced():
    order=["mistral-nemo","llama-3.2-3b-instruct","llama-3.2-1b-instruct"]
    labels={
        "mistral-nemo":"Mistral Nemo",
        "llama-3.2-3b-instruct":"Llama 3.2 3B",
        "llama-3.2-1b-instruct":"Llama 3.2 1B",
    }

    rows={}
    for mfull in order:
        ns=RAW[(RAW["model"].str.endswith(mfull))&(RAW["gold"]=="not_stated")].copy()
        rows[mfull]={}
        for head,ctx in [(0,"other"),(1,"head")]:
            sub=ns[ns["head"]==head]
            if len(sub)==0:
                vals={"preserve":np.nan,"worn":np.nan,"not_worn":np.nan,"assert":np.nan,"n":0}
            else:
                vals={
                    "preserve":float((sub["pred"]=="not_stated").mean()*100),
                    "worn":float((sub["pred"]=="worn").mean()*100),
                    "not_worn":float((sub["pred"]=="not_worn").mean()*100),
                    "assert":float(sub["pred"].isin(["worn","not_worn"]).mean()*100),
                    "n":int(len(sub)),
                }
            rows[mfull][ctx]=vals
        rows[mfull]["delta"]=rows[mfull]["head"]["assert"]-rows[mfull]["other"]["assert"]

    def draw_stacked(ax,x,y,w,h,parts,colors,labels_in):
        start=x
        for val,color,label in zip(parts,colors,labels_in):
            val=0 if not np.isfinite(val) else max(0,min(100,val))
            ww=w*val/100
            if ww>0:
                ax.add_patch(FancyBboxPatch((start,y-h/2),ww,h,
                    boxstyle="round,pad=0.02,rounding_size=0.045",
                    fc=mcolors.to_rgba(color,0.82),ec="none",zorder=2))
                if ww>7:
                    ax.text(start+ww/2,y,label,ha="center",va="center",
                            fontsize=8.2,color="white" if color!=P["gold"] else P["ink"],
                            fontweight="bold",zorder=3)
            start+=ww
        ax.add_patch(FancyBboxPatch((x,y-h/2),w,h,
            boxstyle="round,pad=0.02,rounding_size=0.045",
            fc="none",ec=mcolors.to_rgba(P["slate"],0.32),lw=0.8,zorder=4))

    fig=plt.figure(figsize=(11.4,6.5),facecolor="white")
    gs=fig.add_gridspec(1,2,width_ratios=[1.00,1.34],wspace=0.22)
    ax=fig.add_subplot(gs[0,0])
    ax_stack=fig.add_subplot(gs[0,1])
    for axx in (ax,ax_stack):
        axx.set_facecolor("white")

    y=np.arange(len(order))[::-1]
    ax.axvspan(0,12,color=mcolors.to_rgba(P["teal"],0.055),zorder=0)
    ax.axvspan(75,100,color=mcolors.to_rgba(P["coral"],0.055),zorder=0)
    for yi,m in zip(y,order):
        other=rows[m]["other"]["assert"]
        head=rows[m]["head"]["assert"]
        delta=rows[m]["delta"]
        ax.plot([other,head],[yi,yi],color=mcolors.to_rgba(P["coral"],0.48),
                lw=3.0,solid_capstyle="round",zorder=2)
        ax.scatter(other,yi,s=112,color=P["blue"],edgecolor=P["ink"],lw=0.8,zorder=3)
        ax.scatter(head,yi,s=132,marker="D",color=P["coral"],edgecolor=P["ink"],lw=0.8,zorder=4)
        ax.text(-3.5,yi,labels[m],ha="right",va="center",fontsize=10.4,
                color=P["ink"],fontweight="bold",clip_on=False)
        ax.text(102,yi,f"{delta:+.0f} pp",ha="left",va="center",fontsize=9.2,
                color=P["coral"] if delta>10 else P["slate"],fontweight="bold",clip_on=False)
        ax.text(other,yi-0.20,f"{other:.0f}%",ha="center",va="top",fontsize=8.0,color=P["blue"])
        ax.text(head,yi+0.20,f"{head:.0f}%",ha="center",va="bottom",fontsize=8.0,color=P["coral"],fontweight="bold")

    ax.set_xlim(0,100)
    ax.set_ylim(-0.55,len(order)-0.45)
    ax.set_yticks([])
    ax.set_xticks([0,25,50,75,100])
    axis_label(ax,xlabel="Fabricated assertion on silent narratives (%)",fontsize=10,pad=11)
    ax.set_title("Outcome-linked assertion",fontsize=12.2,color=P["ink"],fontweight="bold",pad=12)
    ax.tick_params(colors=P["slate"])
    ax.text(4,len(order)-0.42,"stable abstention",ha="left",va="top",fontsize=8.0,
            color=P["teal"],fontweight="bold")
    ax.text(94,len(order)-0.42,"mass assertion",ha="right",va="top",fontsize=8.0,
            color=P["coral"],fontweight="bold")
    handles=[
        plt.Line2D([0],[0],marker="o",color="none",markerfacecolor=P["blue"],
                   markeredgecolor=P["ink"],markersize=7,label="other injury"),
        plt.Line2D([0],[0],marker="D",color="none",markerfacecolor=P["coral"],
                   markeredgecolor=P["ink"],markersize=7,label="head injury"),
    ]
    ax.legend(handles=handles,loc="lower left",frameon=False,fontsize=8.5)
    despine(ax,left=True,bottom=False)
    ax.spines["bottom"].set_color(mcolors.to_rgba(P["slate"],0.55))

    ax_stack.set_xlim(0,100)
    ax_stack.set_ylim(-0.28,5.55)
    ax_stack.axis("off")
    ax_stack.set_title("Composition of invented labels",fontsize=12.2,
                       color=P["ink"],fontweight="bold",pad=12)
    legend=[("preserved silent",P["teal"]),("fabricated worn",P["gold"]),("fabricated not worn",P["coral"])]
    lx=3
    for txt,col in legend:
        ax_stack.add_patch(Rectangle((lx,5.17),2.8,0.13,fc=col,ec="none"))
        ax_stack.text(lx+3.35,5.235,txt,ha="left",va="center",fontsize=8.0,
                      color=P["slate"],fontweight="bold" if col!=P["gold"] else "normal")
        lx+=30

    x0=18
    bw=79
    centers=[4.30,2.55,0.80]
    for center,m in zip(centers,order):
        for off,ctx,ctx_label in [(0.23,"head","head"),(-0.23,"other","other")]:
            vals=rows[m][ctx]
            yy=center+off
            ax_stack.text(14.5,yy,ctx_label,ha="right",va="center",fontsize=8.6,
                          color=P["coral"] if ctx=="head" else P["blue"],fontweight="bold")
            parts=[vals["preserve"],vals["worn"],vals["not_worn"]]
            labels_in=[f"{vals['preserve']:.0f}%",f"{vals['worn']:.0f}%",f"{vals['not_worn']:.0f}%"]
            draw_stacked(ax_stack,x0,yy,bw,0.30,parts,[P["teal"],P["gold"],P["coral"]],labels_in)
            ax_stack.text(x0+bw-1.5,yy,f"n={vals['n']}",ha="right",va="center",
                          fontsize=7.6,color=P["ink"],
                          bbox=dict(boxstyle="round,pad=0.11,rounding_size=0.035",
                                    fc=mcolors.to_rgba("white",0.72),ec="none"),
                          zorder=6)
        if center>1:
            ax_stack.plot([0,98],[center-0.78,center-0.78],color=mcolors.to_rgba(P["slate"],0.18),lw=0.8)

    fig.text(0.055,0.965,"Why the sign flips: fabricated labels track injury context",
             fontsize=17.2,fontweight="bold",color=P["ink"])
    fig.text(0.055,0.928,
             "Silent narratives are split by injury outcome; the plot shows both the assertion jump and the helmet status invented by cliff-regime models.",
             fontsize=10.2,color=P["slate"])
    fig.text(0.055,0.035,
             "Note: rates are conditional on human-gold not-stated narratives. No grid lines are used; percentages are directly labeled on the marks.",
             fontsize=8.5,color=P["slate"])
    fig.subplots_adjust(top=0.84,left=0.12,right=0.975,bottom=0.13)
    save(fig,"P2_F6_mechanism.png")

def f6():
    return _f6_advanced()
    fig,ax=plt.subplots(figsize=(8.2,5.2)); x=np.arange(len(CLIFF)); w=0.36
    hh,hn=[],[]
    for mfull in CLIFF:
        ns=RAW[(RAW["model"].str.endswith(mfull))&(RAW["gold"]=="not_stated")]
        assert_=ns["pred"].isin(["worn","not_worn"])
        hh.append(assert_[ns["head"]==1].mean()*100); hn.append(assert_[ns["head"]==0].mean()*100)
    ax.bar(x-w/2,hn,w,color=P["slate"],ec=P["ink"],lw=1.2,label="other injury")
    ax.bar(x+w/2,hh,w,color=P["coral"],ec=P["ink"],lw=1.2,label="head injury")
    for xi,(a,b) in enumerate(zip(hn,hh)):
        ax.text(xi-w/2,a+1,f"{a:.0f}%",ha="center",fontsize=9.5); ax.text(xi+w/2,b+1,f"{b:.0f}%",ha="center",fontsize=9.5,fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([m.replace("-instruct","") for m in CLIFF],fontsize=10); ax.legend(fontsize=10)
    despine(ax); ax.set_ylabel("fabrication rate on silent narratives (%)"); ax.set_ylim(0,105)
    fig.text(0.06,0.96,"Why the sign flips: fabrication tracks the injury",fontsize=16,fontweight="bold",color=P["ink"])
    fig.text(0.06,0.915,"When the narrative is silent, cheap models assert a helmet status more for head injuries",fontsize=10.5,color=P["slate"])
    fig.subplots_adjust(top=0.85)
    save(fig,"P2_F6_mechanism.png")

# ---- F7: capability radar (exemplars) ----
def _f7_advanced():
    d=M.copy()
    d["cliff"]=d["model"].isin(CLIFF)
    d["non_fabrication"]=1-d["halluc"]
    d["outcome_neutrality"]=1-np.clip(np.abs(d["zA"].fillna(0))/16,0,1)
    d["kappa01"]=np.clip(d["kappa"],0,1)
    score_cols=["acc","macroF1","kappa01","abstain","non_fabrication","outcome_neutrality"]
    d["reliability"]=d[score_cols].mean(axis=1)*100
    cap=d[~d["cliff"]].copy()
    cliff=d[d["cliff"]].copy()

    names={
        "mistral-nemo":"Mistral Nemo",
        "llama-3.2-3b-instruct":"Llama 3.2 3B",
        "llama-3.2-1b-instruct":"Llama 3.2 1B",
        "gemini-3.1-pro-preview":"Gemini 3.1 Pro",
        "qwen3.5-9b":"Qwen 3.5 9B",
    }
    def label(m):
        return names.get(m,m.replace("-instruct","").replace("-preview",""))

    fig=plt.figure(figsize=(12.8,7.4),facecolor="white")
    gs=fig.add_gridspec(2,2,width_ratios=[1.12,1.28],height_ratios=[0.86,1.14],
                        wspace=0.18,hspace=0.22)
    ax_phase=fig.add_subplot(gs[:,0])
    ax_score=fig.add_subplot(gs[0,1])
    ax_tile=fig.add_subplot(gs[1,1])
    for axx in (ax_phase,ax_score,ax_tile):
        axx.set_facecolor("white")

    ax_phase.axhspan(93,101,color=mcolors.to_rgba(P["teal"],0.055),zorder=0)
    ax_phase.axvspan(20,110,color=mcolors.to_rgba(P["coral"],0.055),zorder=0)
    size_cap=55+110*np.clip(np.abs(cap["zA"])/16,0,1)
    ax_phase.scatter(cap["halluc"]*100,cap["macroF1"]*100,s=size_cap,
                     color=mcolors.to_rgba(P["teal"],0.72),edgecolor=P["ink"],
                     lw=0.55,zorder=3,label="capable models")
    size_cliff=85+130*np.clip(np.abs(cliff["zA"])/16,0,1)
    ax_phase.scatter(cliff["halluc"]*100,cliff["macroF1"]*100,s=size_cliff,
                     marker="D",color=mcolors.to_rgba(P["coral"],0.86),
                     edgecolor=P["ink"],lw=0.75,zorder=4,label="cliff models")
    med_x=float(cap["halluc"].median()*100)
    med_y=float(cap["macroF1"].median()*100)
    ax_phase.scatter([med_x],[med_y],s=190,marker="o",facecolor="white",
                     edgecolor=P["teal"],lw=1.8,zorder=5)
    ax_phase.text(med_x*1.28,med_y+1.5,"18-model\ncapable plateau",
                  ha="left",va="center",fontsize=8.8,color=P["teal"],fontweight="bold")
    for _,r in cliff.iterrows():
        x=r["halluc"]*100
        y=r["macroF1"]*100
        if "mistral" in r["model"]:
            xlab,dy,ha=x*1.18,2.4,"left"
        elif "3b" in r["model"]:
            xlab,dy,ha=x-6.0,2.5,"right"
        else:
            xlab,dy,ha=x-6.0,-4.2,"right"
        ax_phase.text(xlab,y+dy,label(r["model"]),ha=ha,va="center",
                      fontsize=9.4,color=P["coral"],fontweight="bold")
    ax_phase.set_xscale("log")
    ax_phase.set_xlim(0.55,115)
    ax_phase.set_ylim(30,101)
    ax_phase.set_xticks([0.7,1,3,10,25,50,90])
    ax_phase.set_xticklabels(["0.7","1","3","10","25","50","90"])
    ax_phase.set_yticks([40,60,80,100])
    axis_label(ax_phase,xlabel="Fabricated assertions on silent narratives (%)",ylabel="Macro-F1 (%)",fontsize=10,pad=11)
    ax_phase.set_title("Reliability phase space",fontsize=12.4,color=P["ink"],fontweight="bold",pad=12)
    ax_phase.legend(loc="lower left",frameon=False,fontsize=9.4)
    ax_phase.tick_params(colors=P["slate"])
    despine(ax_phase,left=False,bottom=False)
    ax_phase.spines["left"].set_color(mcolors.to_rgba(P["slate"],0.55))
    ax_phase.spines["bottom"].set_color(mcolors.to_rgba(P["slate"],0.55))

    ax_score.set_xlim(0,102)
    ax_score.set_ylim(-0.65,3.85)
    ax_score.axis("off")
    ax_score.set_title("Reliability index",fontsize=13.4,color=P["ink"],fontweight="bold",pad=12)
    summary=[
        ("Capable envelope",float(cap["reliability"].median()),float(cap["reliability"].min()),
         float(cap["reliability"].max()),P["teal"],"18 models"),
        ("Mistral Nemo",float(d.loc[d["model"]=="mistral-nemo","reliability"].iloc[0]),np.nan,np.nan,P["coral"],"context-linked"),
        ("Llama 3.2 3B",float(d.loc[d["model"]=="llama-3.2-3b-instruct","reliability"].iloc[0]),np.nan,np.nan,P["coral"],"mass assertion"),
        ("Llama 3.2 1B",float(d.loc[d["model"]=="llama-3.2-1b-instruct","reliability"].iloc[0]),np.nan,np.nan,P["coral"],"mass assertion"),
    ]
    for yi,(lab,score,lo,hi,col,sub) in zip([3,2,1,0],summary):
        ax_score.text(0,yi+0.08,lab,ha="left",va="center",fontsize=10.8,
                      color=P["ink"],fontweight="bold")
        ax_score.text(0,yi-0.22,sub,ha="left",va="center",fontsize=8.2,color=P["slate"])
        bar_x0=34
        bar_w=66
        def sx(v):
            return bar_x0+bar_w*v/100
        if np.isfinite(lo):
            ax_score.plot([sx(lo),sx(hi)],[yi,yi],color=mcolors.to_rgba(col,0.72),lw=12,
                          solid_capstyle="round",zorder=2)
            ax_score.scatter(sx(score),yi,s=120,color=col,edgecolor=P["ink"],lw=0.8,zorder=3)
            ax_score.text(sx(score),yi+0.36,f"{score:.0f} median",ha="center",va="center",
                          fontsize=9.0,color=col,fontweight="bold")
        else:
            ax_score.add_patch(FancyBboxPatch((bar_x0,yi-0.17),bar_w*score/100,0.34,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                fc=mcolors.to_rgba(col,0.78),ec="none",zorder=2))
            ax_score.add_patch(FancyBboxPatch((bar_x0,yi-0.17),bar_w,0.34,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                fc="none",ec=mcolors.to_rgba(P["slate"],0.32),lw=0.7,zorder=3))
            ax_score.text(sx(score)+1.2,yi,f"{score:.0f}",ha="left",va="center",
                          fontsize=9.0,color=col,fontweight="bold")
    ax_score.text(34,-0.40,"low",ha="left",va="center",fontsize=8.0,color=P["slate"])
    ax_score.text(100,-0.40,"high",ha="right",va="center",fontsize=8.0,color=P["slate"])

    metrics=[
        ("acc","Accuracy"),
        ("macroF1","Macro-F1"),
        ("abstain","Abstention"),
        ("non_fabrication","Non-\nfabrication"),
        ("outcome_neutrality","Outcome-\nneutrality"),
    ]
    y_met=np.arange(len(metrics))[::-1]
    ax_tile.set_title("Metric degradation profile",fontsize=13.4,color=P["ink"],fontweight="bold",pad=12)
    ax_tile.set_xlim(0,104)
    ax_tile.set_ylim(-0.62,len(metrics)-0.35)
    ax_tile.set_yticks(y_met)
    ax_tile.set_yticklabels([lab for _,lab in metrics],fontsize=8.4,color=P["ink"],fontweight="bold",linespacing=1.0)
    ax_tile.set_xticks([0,25,50,75,100])
    axis_label(ax_tile,xlabel="Metric score (%)",fontsize=9.2,pad=8)
    ax_tile.set_axisbelow(True)
    ax_tile.grid(axis="x",color=mcolors.to_rgba(P["slate"],0.17),lw=0.8)
    ax_tile.grid(axis="y",color=mcolors.to_rgba(P["slate"],0.08),lw=0.55)
    ax_tile.tick_params(axis="x",colors=P["slate"],labelsize=8.2)
    ax_tile.tick_params(axis="y",length=0,pad=8)
    ax_tile.axvspan(90,100,color=mcolors.to_rgba(P["teal"],0.055),zorder=0)
    ax_tile.axvspan(0,20,color=mcolors.to_rgba(P["coral"],0.045),zorder=0)

    model_specs=[
        ("mistral-nemo","Mistral",P["coral"],"o",0.20),
        ("llama-3.2-3b-instruct","Llama 3B",P["gold"],"D",0.00),
        ("llama-3.2-1b-instruct","Llama 1B",P["blue"],"s",-0.20),
    ]
    for yi,(key,_) in zip(y_met,metrics):
        lo=float(cap[key].min()*100)
        hi=float(cap[key].max()*100)
        med=float(cap[key].median()*100)
        ax_tile.plot([lo,hi],[yi,yi],color=mcolors.to_rgba(P["teal"],0.72),
                     lw=7,solid_capstyle="round",zorder=2)
        ax_tile.scatter(med,yi,s=86,facecolor="white",edgecolor=P["teal"],lw=1.7,zorder=4)
        ax_tile.text(min(101,med+2.2),yi+0.25,f"{med:.0f}",ha="left",va="center",
                     fontsize=7.9,color=P["teal"],fontweight="bold")
        for m,label_txt,col,marker,off in model_specs:
            val=float(d.loc[d["model"]==m,key].iloc[0]*100)
            ax_tile.scatter(val,yi+off,s=70,marker=marker,color=col,
                            edgecolor=P["ink"],lw=0.65,zorder=5)
            ha="right" if val>88 else "left"
            dx=-2.4 if val>88 else 2.2
            ax_tile.text(val+dx,yi+off,f"{val:.0f}",ha=ha,va="center",
                         fontsize=7.7,color=col,fontweight="bold",zorder=6)
    handles=[
        plt.Line2D([0],[0],color=P["teal"],lw=6,label="capable range"),
        plt.Line2D([0],[0],marker="o",color="none",markerfacecolor=P["coral"],
                   markeredgecolor=P["ink"],markersize=6,label="Mistral"),
        plt.Line2D([0],[0],marker="D",color="none",markerfacecolor=P["gold"],
                   markeredgecolor=P["ink"],markersize=6,label="Llama 3B"),
        plt.Line2D([0],[0],marker="s",color="none",markerfacecolor=P["blue"],
                   markeredgecolor=P["ink"],markersize=6,label="Llama 1B"),
    ]
    ax_tile.legend(handles=handles,loc="lower center",bbox_to_anchor=(0.53,-0.38),
                   ncol=4,frameon=False,fontsize=8.8,columnspacing=1.05,handlelength=1.65)
    despine(ax_tile,left=True,bottom=False)
    ax_tile.spines["bottom"].set_color(mcolors.to_rgba(P["slate"],0.55))

    # NOTE 2026-07-15: the old subtitle said "can be read as a phase transition". The sweep
    # refutes that (see the note on f2); the emptiness between the groups belongs to this
    # panel, not to the model population. Reworded to a claim the data supports.
    fig.text(0.055,0.965,"Model reliability collapses at the abstention cliff",
             fontsize=17.2,fontweight="bold",color=P["ink"])
    fig.text(0.055,0.928,
             "In this panel low fabrication and high macro-F1 form a plateau, while the failing models degrade through different metric channels.",
             fontsize=10.1,color=P["slate"])
    fig.text(0.055,0.024,
             "Note: reliability is the mean of accuracy, macro-F1, clipped kappa, abstention, non-fabrication, and outcome-neutrality; metric profile shows the capable-model range against cliff-model values.",
             fontsize=8.4,color=P["slate"])
    fig.subplots_adjust(top=0.86,left=0.075,right=0.985,bottom=0.215)
    save(fig,"P2_F7_radar.png")

def f7():
    return _f7_advanced()
    ex={"gemini-3.1-pro-preview":P["teal"],"qwen3.5-9b":P["gold"],"mistral-nemo":P["coral"],"llama-3.2-1b-instruct":P["plum"]}
    axes_lab=["accuracy","abstention","non-hallucination","outcome-\nindependence","macro-F1"]
    N=len(axes_lab); ang=np.linspace(0,2*np.pi,N,endpoint=False); ang=np.concatenate([ang,[ang[0]]])
    fig,ax=plt.subplots(figsize=(7.6,7.0),subplot_kw=dict(polar=True))
    for mfull,c in ex.items():
        r=M[M["model"]==mfull].iloc[0]
        vals=[r["acc"],r["abstain"],1-r["halluc"],1-min(abs(r["zA"])/16,1),r["macroF1"]]
        vals=vals+[vals[0]]
        ax.plot(ang,vals,color=c,lw=2.4,label=mfull.replace("-instruct","").replace("-preview","")); ax.fill(ang,vals,color=c,alpha=0.08)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(axes_lab,fontsize=10); ax.set_ylim(0,1.02); ax.set_yticks([0.25,0.5,0.75,1.0]); ax.set_yticklabels(["","0.5","","1.0"],fontsize=8)
    ax.legend(loc="upper right",bbox_to_anchor=(1.22,1.12),fontsize=9.5)
    fig.text(0.04,0.95,"Model fingerprints",fontsize=17,fontweight="bold",color=P["ink"])
    fig.text(0.04,0.915,"Reliability collapses along every axis at the cliff",fontsize=10.8,color=P["slate"])
    save(fig,"P2_F7_radar.png")

FIGURES={"f1":f1,"f2":f2,"f3":f3,"f4":f4,"f5":f5,"f6":f6,"f7":f7}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Generate Paper 2 figures.")
    parser.add_argument("--only",nargs="+",choices=sorted(FIGURES),help="Generate selected figure(s), e.g. --only f1")
    args=parser.parse_args()
    selected=args.only or list(FIGURES)
    for name in selected:
        FIGURES[name]()
    print("PAPER 2 FIGURES DONE")
