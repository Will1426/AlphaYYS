"""Keep exactly the same resolved trial indices for every option in a comparison."""
def paired_results(n,count,run_batch,*,cancelled=lambda:False):
    rows=[[] for _ in range(count)]
    attempted=rejected=0
    while count and len(rows[0])<n:
        if cancelled():return [],rejected
        want=n-len(rows[0])
        if attempted+want>max(3*n,n+12):
            raise ValueError("共同可结算的对局不足，无法给出这组候选的胜率")
        indices=range(attempted,attempted+want)
        batch=run_batch(indices)
        if cancelled():return [],rejected
        if len(batch)!=count or any(len(row)!=want for row in batch):
            raise ValueError("成对推演结果缺失")
        for column in zip(*batch):
            if any(value is None for value in column):
                rejected+=1
                continue
            for dest,value in zip(rows,column):dest.append(value)
        attempted+=want
    return rows,rejected
