"""FP32 Walsh training maps. One thread owns all eight uses of a coefficient."""
from functools import cache
import mlx.core as mx


def signs():
    # e_d e_r = sign[d,r] e_(d XOR r), oriented Fano lines.
    table=[[1]*8 for _ in range(8)]
    for i in range(1,8):
        table[i][i]=-1
    for a,b,c in ((1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)):
        assert a^b==c
        table[b][a]=table[c][b]=table[a][c]=-1
    return table


@cache
def mapping(rows,cols,shuffle,layout):
    # Inverse row shuffle, followed by the GLU or phase column interleave.
    address=f"""
        constexpr uint I={rows}, J={cols};
        uint idx=thread_position_in_grid.x;
        uint offset=idx/(I*J), i=(idx/J)%I, j=idx%J;
        float acc=0.f;
        for (uint r=0; r<8; ++r) {{
            uint c={"r^offset" if layout in ("oct","xor8") else "(r+offset)&7"};
            uint y=r*I+i, x=c*J+j;
            for (uint n=0;n<{shuffle};++n) y=(y%12)*8+y/12;
    """
    if layout=="splitup":
        assert (rows,cols)==(12,96)
        address+="x=(j%2)*384+(j/48)*192+c*24+(j%48)/2;"
    elif layout=="splitdown":
        assert (rows,cols,shuffle)==(48,12,0)
        address+="y=(y%2)*192+y/2;"
    elif layout=="glu":
        address+="x=(j/(J/2))*(4*J)+c*(J/2)+j%(J/2);"
    elif layout=="src":
        address+="x=j<8 ? (j/2)*16+c*2+j%2 : 64+c*12+j-8;"
    if layout=="oct":
        mask=sum(1<<(8*d+r) for d,line in enumerate(signs()) for r,v in enumerate(line) if v<0)
        address+=f"float sign=(({mask}ul>>(8*offset+r))&1ul) ? -1.f : 1.f;"
    else:
        address+="float sign=(popcount(r&c)&1) ? -1.f : 1.f;"
    address+="uint dest=y*(8*J)+x;"
    forward=mx.fast.metal_kernel(name=f"walsh_{rows}_{cols}_{shuffle}_{layout}",
        input_names=["a"],output_names=["w"],
        source=address+"w[dest]=a[idx]*(sign*0.3535533905932738f); }")
    backward=mx.fast.metal_kernel(name=f"walsh_adj_{rows}_{cols}_{shuffle}_{layout}",
        input_names=["dw"],output_names=["da"],
        source=address+"acc+=sign*dw[dest]; } da[idx]=acc*0.3535533905932738f;")
    def call(kernel,a,shape):
        return kernel(inputs=[a],grid=(8*rows*cols,1,1),threadgroup=(128,1,1),
                      output_shapes=[shape],output_dtypes=[mx.float32])[0]
    @mx.custom_function
    def op(a):
        return call(forward,a,(8*rows,8*cols))
    @op.vjp
    def adj(a,g,w):
        return call(backward,g,a.shape)
    return op


def expand_fast(p,read_layout="plain"):
    compact="byte_bias" in p
    z=dict(E=p["E"]@p["Eproj"],gate=p["gate"]@p["gateproj"],near=p["near"],route=p["route"])
    for key,a in p.items():
        if key.startswith("clock"):
            z[key]=a
        if a.ndim!=3:
            continue
        g,i,j=a.shape
        assert g==8 and a.dtype==mx.float32
        layout="glu" if key.startswith("glu") else "src" if key.startswith("src") else "plain"
        if key.startswith("read"):
            layout=read_layout
        n=int(key[-1]) if key.startswith(("glu","src","lag")) else 0
        assert (not n or i==12) and (layout!="src" or j==20)
        z[key]=mapping(i,j,n,layout)(a)
    if compact:
        z["gate"]=z["gate"]+mx.pad(p["byte_bias"],[(0,768)])
        z["decoder"]=p["E"]
        for k in ("out","other"):
            z[k]=z[k]@p["Eproj"].T
    return z
