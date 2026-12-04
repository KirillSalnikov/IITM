"""Rebuild the manual's vector figures from the accompanying data and repository example."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle
from matplotlib.colors import ListedColormap

doc = Path(__file__).resolve().parent
data = doc / "data"
out = doc / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.axisbelow":True, "pdf.fonttype":42,
                     "axes.edgecolor":"#50646a", "axes.labelcolor":"#19343d",
                     "text.color":"#19343d", "xtick.color":"#354b52","ytick.color":"#354b52"})
teal, blue, rust, gold = "#087e78", "#285888", "#bc4c35", "#ae761d"
colors=[teal,rust,blue,gold,"#714a86","#344853"]
labels=["11","12","22","33","34","44"]
def save(fig, name):
    fig.savefig(out/(name+".pdf"), bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
def charts(n=2, size=(7.1,2.7)):
    return plt.subplots(1,n,figsize=size,layout="constrained")
def angular(ax):
    ax.set(xlim=(0,180), xticks=[0,30,60,90,120,150,180],xlabel="Угол рассеяния Θ, градусы")
    ax.grid(alpha=.22)
def load(name):
    return np.genfromtxt(data/name,delimiter=",",names=True)
def geometry():
    fig,(ax,bx)=charts()
    u=np.arange(6)*np.pi/3
    ax.add_patch(Polygon(np.c_[np.cos(u),np.sin(u)],facecolor="#daf2eb",edgecolor=teal,lw=2))
    ax.add_patch(Circle((0,0),.94,fill=False,ls="--",ec=rust))
    ax.annotate("",(0,np.sqrt(3)/2),(0,-np.sqrt(3)/2),arrowprops={"arrowstyle":"<->","color":blue})
    ax.text(.05,.07,"D",color=blue);ax.set_title("Поперечное сечение")
    h=1.6495721976846451
    bx.add_patch(Rectangle((-1,-h),2,2*h,facecolor="#daf2eb",edgecolor=teal, lw=2))
    for rad,style in [(1,"-"),(1.36,"--"),(np.hypot(h,2/np.sqrt(3)),":")]:
        bx.add_patch(Circle((0,0),rad,ec=rust,fill=False,ls=style,lw=1.4))
    bx.annotate("",(1.15,h),(1.15,-h),arrowprops={"arrowstyle":"<->","color":blue})
    bx.text(1.21,.06,"H",color=blue);bx.set_title("Разрез через середины граней")
    for a,v in [(ax,1.17),(bx,2.16)]:
        a.set(xlim=(-v,v),ylim=(-v,v),aspect="equal");a.axis("off")
    save(fig,"geometry")
def structure():
    fig,(ax,bx)=charts(size=(7.2,2.95))
    L=5
    modes=[(l,m,p) for l in range(1,L+1) for m in range(-l,l+1) for p in (0,1)]
    codes=np.array([2*(m%6)+(p-l-m)%2 for l,m,p in modes])
    ax.imshow(codes[:,None]==codes[None,:],cmap=ListedColormap(["#f0f3f2",teal]),interpolation="nearest")
    ax.set(xlabel="Входящая мода",ylabel="Исходящая мода",title="Разрешённые связи, L = 5")
    v=np.loadtxt(data/"block_abs.csv",delimiter=",");im=bx.imshow(np.maximum(-9,np.log10(np.maximum(v,1e-300))),cmap="viridis",vmin=-9,vmax=0,interpolation="nearest")
    bx.set(xlabel="Столбец блока",ylabel="Строка блока",title="Вычисленный блок s1p0, L = 12")
    fig.colorbar(im,ax=bx,shrink=.8,label=r"$\log_{10}|T_{ij}|$")
    save(fig,"blocks")
def scattering():
    v=np.loadtxt(doc.parents[1]/"examples/sciice-ka80/iitm.csv",delimiter=",",skiprows=1)
    fig,axes=plt.subplots(2,3,figsize=(7.15,4.35),layout="constrained")
    for j,(ax,lab) in enumerate(zip(axes.flat,labels)):
        theta=v[:,0]; y=v[:,j+1] if j==0 else v[:,j+1]/v[:,1]
        ax.plot(theta,y,color=colors[j],lw=1.15)
        if not j:ax.set_yscale("log")
        ax.set_title(r"$M_{11}$, мкм²/ср" if not j else "$M_{"+lab+"}/M_{11}$")
        ax.set(xlim=(0,180),xticks=[0,60,120,180]);ax.grid(alpha=.22)
        if j>=3:ax.set_xlabel("Θ, градусы")
    save(fig,"mueller")
def convergence():
    v=load("grid_error.csv");theta=v["theta_deg"]
    fig,axes=plt.subplots(2,3,figsize=(7.15,4.1),layout="constrained")
    for j,(ax,lab) in enumerate(zip(axes.flat,labels)):
        e=v["M"+lab]; k=np.argmax(e)
        ax.plot(theta,e,color=colors[j],lw=1.05);ax.axhline(1,color="#727b7d",ls="--",lw=.8)
        ax.scatter(theta[k],e[k],c=colors[j],s=20,clip_on=False)
        ax.set(xlim=(0,180),ylim=(0,1.18*max(1,e[k])),xticks=[0,60,120,180],
               title="$M_{"+lab+"}$   "+f"{e[k]:.2f}% · {theta[k]:g}°");ax.grid(alpha=.2)
        if j>=3:ax.set_xlabel("Θ, градусы")
        if j%3==0:ax.set_ylabel("Расхождение, %")
    save(fig,"convergence")
def sizes():
    v=load("series.csv");fig,axes=charts(size=(7.1,2.7))
    for ax,y,title in zip(axes,["M11_180","LDR_180"],[r"$M_{11}(180^\circ)$, мкм²/ср","LDR(180°)"]):
        for passed,marker,co,lab in [(1,"o",teal,"Допуск 1% пройден"),(0,"x",rust,"Сходимость открыта")]:
            m=v["passed"]==passed
            ax.scatter(v["ka_eq"][m],v[y][m],s=10,marker=marker,color=co,label=lab,lw=.8)
        ax.set(xscale="log",yscale="log",xlabel="Размер ka",ylabel=title);ax.grid(alpha=.22,which="major")
    axes[0].legend(fontsize=7,loc="best",frameon=False)
    save(fig,"series")
def timings():
    v=np.genfromtxt(data/"timings.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
    fig,axes=charts(size=(7.1,2.3))
    for ax,k,title in zip(axes,["ka20","ka76.32_32layers"],["ka = 20 · вся матрица и среднее","ka = 76,32 · 32 слоя, 8 блоков"]):
        for j,(tag,co) in enumerate([("before_all",blue),("rules",teal)]):
            vals=v["seconds"][(v["case"]==k)&(v["binary"]==tag)]
            ax.barh(j,vals.mean(),height=.33,color=co,alpha=.72)
            ax.scatter(vals,[j]*len(vals),color="#1e3036",zorder=3,s=13)
            ax.text(vals.max()*1.025,j,f"{vals.mean():.2f} с",va="center",fontsize=8)
        ax.set(xlabel="Полное время теста, с",yticks=[0,1],yticklabels=["До","После"],xlim=(0,1.29*max(v["seconds"][v["case"]==k])),ylim=(-.53,1.53),title=title);ax.invert_yaxis();ax.grid(axis="x",alpha=.22)
    save(fig,"timings")
def layers():
    v=load("layers.csv")
    fig,axes=charts(size=(7.1,2.7))
    ax,bx=axes
    ax.plot(v["r"],v["coverage"],"o-",ms=3,color=teal)
    ax.set(xlabel="Безразмерный радиус r",ylabel="Доля поверхности в призме",ylim=(-.03,1.04))
    for cut in (.22,.94):
        ax.axhline(cut,ls="--",color=rust,lw=.8);ax.annotate(f"{cut:.2f}",(v["r"][-1],cut),ha="right",va="bottom",fontsize=7)
    bx.semilogy(v["r"],v["T_norm"],"o-",ms=2.5,color=blue,label=r"$\Vert T_j\Vert _F$")
    bx.semilogy(v["r"][1:],v["delta_norm"][1:],"o-",ms=2.5,color=rust,label=r"$\Vert T_j-T_{j-1}\Vert _F$")
    bx.set(xlabel="Безразмерный радиус r",ylabel="Норма блока");bx.legend(frameon=False,fontsize=8)
    for a in axes:a.grid(alpha=.22)
    save(fig,"layers")

def mbs():
    root=doc.parents[1]/"examples/sciice-ka80"
    a=np.loadtxt(root/"iitm.csv",delimiter=",",skiprows=1)
    b=np.loadtxt(root/"mbs.csv",delimiter=",",skiprows=1)
    from scipy.fft import dct
    c=dct(a[:,1],type=1)/(len(a)-1);c[[0,-1]]*=.5
    basis=np.cos(np.deg2rad(b[:,0,None])*np.arange(295))
    ref=basis@c[:295];err=100*abs(b[:,1]-ref)/ref
    fig,(ax,bx)=charts(size=(7.1,2.65));ax.semilogy(a[:,0],a[:,1],c=teal,label="IITM")
    ax.semilogy(b[:,0],b[:,1],"o",ms=2.7,color=rust,label="MBS-fast");ax.legend(frameon=False,fontsize=8)
    ax.set_ylabel(r"$M_{11}$, мкм²/ср")
    j=np.argmax(err);bx.plot(b[:,0],err,".-",c=blue,lw=.8,ms=4)
    bx.scatter(b[j,0],err[j],c=rust,s=25);bx.set_ylim(0,1.25*max(err))
    bx.annotate(f"{err[j]:.2f}% · {b[j,0]:.2f}°",(b[j,0],err[j]),xytext=(-4,7),textcoords="offset points",ha="right")
    bx.set_ylabel("Расхождение, %")
    for a0 in (ax,bx):angular(a0)
    save(fig,"mbs")

def shell_sequence():
    """Boundary of the intersection of the ball and the prism along each ray."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    v = load("layers.csv")
    b = v["r"][0]
    h, side = 1.6495721976846451*b, 2*b/np.sqrt(3)
    phi, theta = np.meshgrid(np.linspace(0, 2*np.pi, 97), np.linspace(0, np.pi, 81))
    ux, uy, uz = np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)
    plane = np.maximum.reduce([ux*np.cos(a)+uy*np.sin(a) for a in np.arange(6)*np.pi/3])
    boundary = np.minimum(h/np.maximum(np.abs(uz), 1e-12), b/np.maximum(plane, 1e-12))
    fig = plt.figure(figsize=(7.1, 3.95))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], left=.025, right=.985,
                            top=.91, bottom=.16, hspace=.0, wspace=.08)
    previous = 0.
    vertices = np.pi/6 + np.arange(7)*np.pi/3
    for col, j in enumerate([0, 6, 14, 24]):
        r = v["r"][j]
        ax = fig.add_subplot(grid[0,col], projection="3d", proj_type="ortho")
        radius = np.minimum(r, boundary)
        points = np.stack([radius*ux, radius*uy, radius*uz], axis=-1)
        faces = np.stack([points[:-1,:-1], points[1:,:-1], points[1:,1:], points[:-1,1:]],axis=2)
        normals = np.cross(faces[:,:,1]-faces[:,:,0], faces[:,:,2]-faces[:,:,0])
        normals /= np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-20)
        light = .72 + .28*np.clip(normals @ np.array([.35,-.4,.84]),-1,1)
        fresh = (np.linalg.norm(faces.mean(axis=2),axis=-1)>previous) & (j>0)
        rgb = np.where(fresh[:,:,None], to_rgb("#eea142"), to_rgb("#39a79f"))
        shape = Poly3DCollection(faces.reshape(-1,4,3), facecolors=(rgb*light[:,:,None]).reshape(-1,3),
                                 linewidth=0, rasterized=True)
        ax.add_collection3d(shape)
        for z in [-h,h]:
            ax.plot(side*np.cos(vertices),side*np.sin(vertices),z,color="#687779",lw=.55,alpha=.65)
        for a in vertices[:-1]:
            ax.plot([side*np.cos(a)]*2,[side*np.sin(a)]*2,[-h,h],color="#687779",lw=.5,alpha=.5)
        ax.set(xlim=(-side,side),ylim=(-side,side),zlim=(-h,h))
        ax.set_box_aspect((side,side,h),zoom=1.16)
        ax.view_init(elev=15,azim=-73); ax.set_axis_off()
        ax.set_title("Ядро Ми" if not j else f"Слой {j} из 24",fontsize=9,pad=0)
        bx = fig.add_subplot(grid[1,col],aspect="equal")
        rect=Rectangle((-side,-h),2*side,2*h,fill=False,lw=1,ec="#687779");bx.add_patch(rect)
        for rr,face in [(r,"#f2b35e" if j else "#82c9c3"),(previous,"#82c9c3")]:
            if rr>0:
                circ=Circle((0,0),rr,color=face,lw=0);bx.add_patch(circ);circ.set_clip_path(rect)
        outline=Circle((0,0),r,fill=False,ec=blue,lw=.9,ls="--")
        bx.add_patch(outline);bx.set(xlim=(-h*1.25,h*1.25),ylim=(-h*1.25,h*1.25))
        bx.set_axis_off();bx.text(.5,-.05,f"$r={r:.2f}$",transform=bx.transAxes,ha="center",fontsize=8)
        previous=r
    fig.legend(handles=[Patch(color="#82c9c3",label="Материал предыдущего кадра"),
                        Patch(color="#f2b35e",label="Добавлено между кадрами"),
                        Line2D([],[],c=blue,ls="--",label="Текущий радиус")],
               loc="lower center",ncol=3,frameon=False,fontsize=8)
    save(fig,"shell_sequence")

def grid_scaling():
    v=load("size_checks.csv")
    fig,ax=plt.subplots(2,1,figsize=(7.1,4.55),layout="constrained",sharex=True)
    for field,label,co in [("L","Порядок L",teal),("nr",r"Радиальные узлы $N_r$",blue),
                           ("ntheta",r"Полярные узлы $N_\vartheta$",rust)]:
        ax[0].plot(v["ka"],v[field],color=co,lw=1.7,label=label)
    ax[0].set(yscale="log",ylabel="Последняя сетка",yticks=[64,128,256,512,1024],
              yticklabels=["64","128","256","512","1024"])
    for field,label,co in [("mueller_pct","6 элементов Мюллера",blue),("ldr_pct","LDR(180°)",rust)]:
        ax[1].plot(v["ka"],v[field],".-",color=co,ms=2.7,lw=.95,label=label)
    ax[1].axhline(1,ls="--",color="#444",lw=1,label="Допуск 1%")
    ax[1].set(yscale="log",ylabel="Расхождение, %",xlabel="Размер ka")
    for a in ax:
        a.set_xscale("log");a.grid(alpha=.2)
        a.axvspan(27.3239075,v["ka"].max(),color=rust,alpha=.09)
        a.set_xlim(.215,84);a.legend(frameon=False,fontsize=8,loc="upper left",ncol=3)
    ax[0].set_ylim(45,1800)
    ax[1].set_ylim(5e-4,9)
    from matplotlib.ticker import FixedLocator,FixedFormatter
    ticks=[.25,.5,1,2,5,10,20,40,80]
    ax[1].xaxis.set_major_locator(FixedLocator(ticks))
    ax[1].xaxis.set_major_formatter(FixedFormatter([str(x) for x in ticks]))
    save(fig,"grid_scaling")

def resource_scaling():
    v=load("size_checks.csv")
    r=np.genfromtxt(data/"block_resources.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.1,3.55),layout="constrained")
    for backend,key,scale,label,co in [
        ("cpu","maxrss_kib",2**20,"ОЗУ процесса CPU",blue),
        ("cuda","maxrss_kib",2**20,"ОЗУ процесса CUDA",teal),
        ("cuda","vram_sample_bytes",2**30,"VRAM процесса CUDA",rust)]:
        rows=r[r["backend"]==backend]
        ax.plot(rows["ka"],rows[key]/scale,"o-",ms=3.5,color=co,label=label)
    ax.plot(v["ka"],v["so3_plan_gib"],"--",color="#70558c",label="ОЗУ среднего, оценка")
    ax.set(xlabel="Размер ka",ylabel="Память, ГиБ",yscale="log",xlim=(0,80))
    bx.scatter(v["ka"],v["node_elapsed_s"]/60,s=8,color=blue,label="Размер со всеми сетками")
    bx.plot(v["ka"],v["final_average_s"]/60,".",ms=2.7,color=teal,label="Среднее на последней сетке")
    bx.set(xlabel="Размер ka",ylabel="Время, мин",yscale="log",xlim=(0,80))
    for a in (ax,bx):
        a.legend(frameon=False,fontsize=7.5,loc="upper left");a.grid(alpha=.2)
    save(fig,"resource_scaling")


def axis_sensitivity():
    v = np.genfromtxt(data/"axis_checks.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7.1,2.25),layout="constrained")
    sizes = np.unique(v["ka"])
    for j,(key,label,co) in enumerate([("L","Порядок L",teal),("nr",r"Радиальные узлы $N_r$",blue),
                                        ("ntheta",r"Полярные узлы $N_\vartheta$",rust)]):
        heights=[]
        for ka in sizes:
            rows=v[(v["ka"]==ka)&(v["axis"]==key)]
            if len(rows)>1:
                rows=rows[rows["L"]==54]
            assert len(rows)==1
            heights.append(max(rows["mueller_pct"][0],rows["ldr_pct"][0]))
        ax.bar(np.arange(3)+(j-1)*.23,heights,width=.21,color=co,label=label)
    ax.axhline(1,lw=.9,ls="--",color="#414e51")
    ax.set(yscale="log",ylim=(.0005,25),ylabel="Большее расхождение, %",xticks=np.arange(3),
           xticklabels=[f"ka = {x:.2f}" for x in sizes])
    ax.legend(loc="upper left",frameon=False,ncol=3,fontsize=7.8)
    ax.grid(axis="y",alpha=.22)
    save(fig,"axis_sensitivity")

def absorbing_column():
    import csv
    with (data/"absorbing_column.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    fig, axes = charts(size=(7.1,2.4))
    for method, label, color in [("radial","Радиальная компонента",rust),
                                 ("face-normal","Нормаль к грани",teal)]:
        rows = [r for r in samples if r["method"] == method]
        for ax, metric in zip(axes, ("mueller_pct","ldr_pct")):
            ax.plot([int(r["upper_L"]) for r in rows], [float(r[metric]) for r in rows],
                    "-o", ms=4, color=color, label=label)
    axes[0].set_ylabel("Максимум по углам, % от M11")
    axes[1].set_ylabel("Изменение LDR при 180°, %")
    for ax in axes:
        ax.set(xlabel="Уточнённый порядок L (шаг 8)", xticks=[56,64,72], ylim=(0,None))
        ax.axhline(1,lw=.8,ls="--",color="#414e51")
        ax.grid(alpha=.22)
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,"absorbing_column")

if __name__=="__main__":
    geometry();structure();scattering();convergence();sizes();timings();layers();mbs()
    shell_sequence();grid_scaling();resource_scaling();axis_sensitivity()
    absorbing_column()
