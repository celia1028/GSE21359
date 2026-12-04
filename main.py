#项目名称
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

#读取
data_original = pd.read_csv('original.csv',encoding='utf-8')
data = data_original.set_index('Name').T
#去重
data = data.drop_duplicates()
#log2化
data_f=data.iloc[:,4:].astype(np.float64)
data_f = np.log2(data_f.values)
data.iloc[:,4:] = data_f
mark = ['NS' if str(s)[0]=='n' else 'S' if str(s)[0]=='s' else 'COPD' for s in data.loc[:,'smoking.status']]
group = data.iloc[:, 4:].groupby(mark)
#正态分布判断
def is_normal(label,column_name):
    each_group = group.get_group(label)
    array = each_group[column_name]
    stat,p = stats.shapiro(array)
    if p>0.05:
        return True
    else:
        return False

NS_p = []
S_p = []
COPD_p = []
for i in group.get_group('NS').columns:
    p_stat = is_normal('NS',i)
    if p_stat:
        NS_p.append(i)
    else:
        continue
for i in group.get_group('S').columns:
    p_stat = is_normal('S',i)
    if p_stat:
        S_p.append(i)
    else:
        continue
for i in group.get_group('COPD').columns:
    p_stat = is_normal('COPD',i)
    if p_stat:
        COPD_p.append(i)
    else:
        continue

#转换成float64
NS_new = group.get_group('NS')[NS_p]
S_new = group.get_group('S')[S_p]
COPD_new = group.get_group('COPD')[COPD_p]
NS_f=NS_new.astype(np.float64)
S_f=S_new.astype(np.float64)
COPD_f=COPD_new.astype(np.float64)

#levene + ANOVA + welch t-test
p_f_lst_2t = {}
p_f_lst_3t = {}
for i in data.columns:
    if i in NS_f.columns and i in S_f.columns and i in COPD_f.columns:
        gene_i_ns = NS_f[i]
        gene_i_s = S_f[i]
        gene_i_copd = COPD_f[i]
        ns = gene_i_ns.dropna().to_numpy()
        s = gene_i_s.dropna().to_numpy()
        copd = gene_i_copd.dropna().to_numpy()
        p_le = stats.levene(ns,s,copd)[1]
        if p_le > 0.05:
            p_f = stats.f_oneway(ns,s,copd).pvalue
            if p_f <= 0.05:
                NS_S_t_p = stats.ttest_ind(ns,s,equal_var=False)[1]
                NS_COPD_t_p = stats.ttest_ind(ns,copd,equal_var=False)[1]
                S_COPD_t_p = stats.ttest_ind(s,copd,equal_var=False)[1]
                alpha = 0.05/3
                if NS_S_t_p <= alpha and NS_COPD_t_p <= alpha and S_COPD_t_p <= alpha:
                    p_f_lst_3t[i] = [p_f,NS_S_t_p,NS_COPD_t_p,S_COPD_t_p]

#log2FC筛选显著上调/下调基因
gene_up = {}
gene_down = {}

for i in p_f_lst_3t.keys():
    mean_NS = np.mean(NS_new[i].dropna())
    mean_S = np.mean(S_new[i].dropna())
    mean_COPD = np.mean(COPD_new[i].dropna())
    log2FC_NS_S = mean_S-mean_NS
    log2FC_NS_COPD = mean_COPD-mean_NS
    log2FC_S_COPD = mean_COPD-mean_S
    if log2FC_NS_S > 0 and log2FC_NS_COPD > 0 and log2FC_S_COPD > 0:
        gene_up[i] = p_f_lst_3t[i]
        gene_up[i].extend([log2FC_NS_S,log2FC_NS_COPD,log2FC_S_COPD])
    elif log2FC_NS_S < 0 and log2FC_NS_COPD < 0 and log2FC_S_COPD < 0:
        gene_down[i] = p_f_lst_3t[i]
        gene_down[i].extend([log2FC_NS_S,log2FC_NS_COPD,log2FC_S_COPD])

#排序
gene_up_sorted_lst = sorted(gene_up.items(),key = lambda x:(max(x[1][1],x[1][2],x[1][3]),-min(x[1][4],x[1][5],x[1][6])))
gene_down_sorted_lst = sorted(gene_down.items(),key = lambda x:(max(x[1][1],x[1][2],x[1][3]),max(x[1][4],x[1][5],x[1][6])))

#结果写成dataframe
up_gene_index = [x[0] for x in gene_up_sorted_lst]
up_gene_data = [x[1] for x in gene_up_sorted_lst]
column_p = ['p_f','NS_S_t_p','NS_COPD_t_p','S_COPD_t_p','log2FC_NS_S','log2FC_NS_COPD','log2FC_S_COPD']
up_gene_df = pd.DataFrame(up_gene_data,index = up_gene_index,columns=column_p)
up_gene_df.to_csv('up_gene_df.csv')

down_gene_index = [x[0] for x in gene_down_sorted_lst]
down_gene_data = [x[1] for x in gene_down_sorted_lst]
column_p = ['p_f','NS_S_t_p','NS_COPD_t_p','S_COPD_t_p','log2FC_NS_S','log2FC_NS_COPD','log2FC_S_COPD']
down_gene_df = pd.DataFrame(down_gene_data,index = down_gene_index,columns=column_p)
down_gene_df.to_csv('down_gene_df.csv')

#绘制2张条形图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
#获取基因名称和对应的log2FC的列表
gene_up_lst= [x[0] for x in gene_up_sorted_lst]
gene_down_lst = [x[0] for x in gene_down_sorted_lst]
up_gene_log2FC_NS_S_lst = [x[1][4] for x in gene_up_sorted_lst]
up_gene_log2FC_NS_COPD_lst = [x[1][5] for x in gene_up_sorted_lst]
down_gene_log2FC_NS_S_lst = [x[1][4] for x in gene_down_sorted_lst]
down_gene_log2FC_NS_COPD_lst = [x[1][5] for x in gene_down_sorted_lst]

g1 = up_gene_log2FC_NS_S_lst
g2 = up_gene_log2FC_NS_COPD_lst
g3 = down_gene_log2FC_NS_S_lst
g4 = down_gene_log2FC_NS_COPD_lst
x1 = np.arange(len(gene_up_lst))
x2 = np.array([0,0.6])
width1 = 0.35
width2 = 0.1
#图1
bar1 = ax1.bar(x1-width1/2, g1, width1, label="NS/S",color="#4472C4")
bar2 = ax1.bar(x1+width1/2, g2, width1, label="NS/COPD",color="#ED7D31")
ax1.set_xlabel('Genes with upregulated expression',fontsize=15)
ax1.set_ylabel('log2FC')
ax1.set_xticks(x1)
ax1.set_xticklabels(gene_up_lst, rotation=40, ha="right", fontsize=7.8)
ax1.legend()
#图2
bar3 = plt.bar(x2-width2/2, g3, width2, label="NS/S",color="#4472C4")
bar4 = plt.bar(x2+width2/2, g4, width2, label="NS/COPD",color="#ED7D31")
ax2.set_xlabel('Genes with downregulated expression',fontsize=15)
ax2.set_ylabel('log2FC')
ax2.set_xticks(x2)
ax2.set_xticklabels(gene_down_lst, rotation=40, ha="right", fontsize=12)
ax2.legend()

plt.savefig("Genes associated with smoking and smoking-induced diseases.png", dpi=300, bbox_inches="tight")
plt.tight_layout()
plt.show()