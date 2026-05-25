import os, glob

d23 = glob.glob('aditi/caaqms/delhi_caaqms_15min_data/data/*.csv')
d22 = glob.glob('aditi/caaqms/delhi_caaqms_15min_data/data_2022/*.csv')

s23 = set([os.path.basename(x).split('site_')[1].split('_Delhi')[0] for x in d23 if 'site_' in x])
s22 = set([os.path.basename(x).split('site_')[1].split('_Delhi')[0] for x in d22 if 'site_' in x])

extra = s22 - s23
missing = s23 - s22
print("Extra in 2022:", extra)
print("Missing in 2022:", missing)

for f in d22:
    for e in extra:
        if e in f:
            print("Removing extra file:", f)
            os.remove(f)
