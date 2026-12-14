// Exact four-dimensional interval join for six gear slots. Python verifies actual set bonuses.
using System;
using System.IO;
using System.Collections.Generic;

class CalculatorJoin {
    class Piece {
        public int Id, Slot;
        public double[] V = new double[4];
    }
    class Half {
        public Piece[][] G;
        public double[] Min = new double[4], Max = new double[4];
        public Half(Piece[][] groups) {
            G=groups;
            for(int d=0;d<4;d++) foreach(var g in G) {
                double lo=double.MaxValue,hi=double.MinValue;
                foreach(var p in g) { lo=Math.Min(lo,p.V[d]); hi=Math.Max(hi,p.V[d]); }
                Min[d]+=lo;Max[d]+=hi;
            }
        }
    }
    class Entry { public Piece P,Q,R; public Entry Next; }
    static double[] lo=new double[4],hi=new double[4],bin=new double[4];
    static BinaryWriter writer;
    static long Hash(int a,int b,int c,int d) {
        unchecked { return (((a*1000000007L+b)*1000000009L+c)*1000000033L+d); }
    }
    static void Walk(Half own,Half other,Action<Piece,Piece,Piece,double[]> act) {
        int dim=0;
        double best=0;
        var g=own.G;
        for(int d=0;d<4;d++) {
            double v=(own.Max[d]-own.Min[d])/(hi[d]-lo[d]+other.Max[d]-other.Min[d]+1e-6);
            if(v>best) {best=v;dim=d;}
        }
        var sorted=(Piece[])g[2].Clone();
        Array.Sort(sorted,(a,b)=>a.V[dim].CompareTo(b.V[dim]));
        double[] vmin=new double[4],vmax=new double[4],tot=new double[4],baseSum=new double[4];
        for(int d=0;d<4;d++) {vmin[d]=lo[d]-other.Max[d]-1e-7;vmax[d]=hi[d]-other.Min[d]+1e-7;}
        foreach(var a in g[0]) foreach(var b in g[1]) {
            for(int d=0;d<4;d++) baseSum[d]=a.V[d]+b.V[d];
            double limit=vmax[dim]-baseSum[dim], start=vmin[dim]-baseSum[dim];
            int left=0,right=sorted.Length;
            while(left<right) {int mid=(left+right)/2;if(sorted[mid].V[dim]<start)left=mid+1;else right=mid;}
            for(int j=left;j<sorted.Length && sorted[j].V[dim]<=limit;j++){
                var c=sorted[j];int d=0;
                for(;d<4;d++){tot[d]=baseSum[d]+c.V[d];if(tot[d]<vmin[d] || tot[d]>vmax[d]) break;}
                if(d==4)act(a,b,c,tot);
            }
        }
    }
    static void Join(Half l,Half r) {
        var table=new Dictionary<long,Entry>();
        for(int i=0;i<4;i++) bin[i]=Math.Max(hi[i]-lo[i]+1e-6,(l.Max[i]-l.Min[i])/192.0);
        Walk(l,r,delegate(Piece a,Piece b,Piece c,double[] v) {
            long key=Hash((int)Math.Floor(v[0]/bin[0]),(int)Math.Floor(v[1]/bin[1]),(int)Math.Floor(v[2]/bin[2]),(int)Math.Floor(v[3]/bin[3]));
            Entry e;table.TryGetValue(key,out e);table[key]=new Entry{P=a,Q=b,R=c,Next=e};
        });
        if(table.Count==0)return;
        var lower=new int[4];var upper=new int[4];
        Walk(r,l,delegate(Piece a,Piece b,Piece c,double[] v) {
            for(int i=0;i<4;i++){lower[i]=(int)Math.Floor((lo[i]-v[i]-1e-7)/bin[i]);upper[i]=(int)Math.Floor((hi[i]-v[i]+1e-7)/bin[i]);}
            for(int x=lower[0];x<=upper[0];x++)for(int y=lower[1];y<=upper[1];y++)for(int z=lower[2];z<=upper[2];z++)for(int w=lower[3];w<=upper[3];w++){
                Entry e;if(!table.TryGetValue(Hash(x,y,z,w),out e))continue;
                for(;e!=null;e=e.Next){
                    int d=0;for(;d<4;d++){double total=e.P.V[d]+e.Q.V[d]+e.R.V[d]+v[d];if(total<lo[d]-1e-7||total>hi[d]+1e-7)break;}
                    if(d!=4)continue;
                    writer.Write(e.P.Id);writer.Write(e.Q.Id);writer.Write(e.R.Id);writer.Write(a.Id);writer.Write(b.Id);writer.Write(c.Id);
                }
            }
        });
    }
    static void Solve(Piece[][] groups){
        double best=double.MaxValue;
        int[] left=null,right=null;
        for(int mask=1;mask<63;mask++){
            var a=new List<int>();var b=new List<int>();double na=1,nb=1;
            for(int i=0;i<6;i++)if((mask&(1<<i))!=0){a.Add(i);na*=groups[i].Length;}else{b.Add(i);nb*=groups[i].Length;}
            if(a.Count!=3 || na>nb || nb+na*.7>=best)continue;
            best=nb+na*.7;left=a.ToArray();right=b.ToArray();
        }
        Array.Sort(left,(a,b)=>groups[b].Length.CompareTo(groups[a].Length));
        var full=groups[left[0]];
        var a1=groups[left[1]];var a2=groups[left[2]];
        int chunk=Math.Max(1,Math.Min(full.Length,Math.Max(1,1200000/(a1.Length*a2.Length))));
        var r=new Half(new Piece[][]{groups[right[0]],groups[right[1]],groups[right[2]]});
        for(int start=0;start<full.Length;start+=chunk){
            var block=new Piece[Math.Min(chunk,full.Length-start)];Array.Copy(full,start,block,0,block.Length);
            Join(new Half(new Piece[][]{block,a1,a2}),r);
        }
    }
    public static void Main() {
        var input=new BinaryReader(new BufferedStream(Console.OpenStandardInput(),65536));
        writer=new BinaryWriter(new BufferedStream(Console.OpenStandardOutput(),65536));
        while(input.ReadInt32()!=0){
            for(int i=0;i<4;i++)lo[i]=input.ReadDouble();
            for(int i=0;i<4;i++)hi[i]=input.ReadDouble();
            var groups=new Piece[6][];
            for(int i=0;i<6;i++){
                var g=groups[i]=new Piece[input.ReadInt32()];
                for(int j=0;j<g.Length;j++){var p=g[j]=new Piece{Id=input.ReadInt32(),Slot=i};for(int k=0;k<4;k++)p.V[k]=input.ReadDouble();}
            }
            Solve(groups);writer.Write(-1);writer.Flush();
        }
    }
}