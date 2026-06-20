import csv
import sys
import numpy as np

def generate_dummy(in_csv, out_csv):
    with open(in_csv, 'r') as f_in, open(out_csv, 'w', newline='') as f_out:
        reader = csv.reader(f_in)
        writer = csv.writer(f_out)
        
        header = next(reader)
        writer.writerow(header)
        
        for row in reader:
            if not row or row[0].startswith('#'):
                continue
            
            # extract
            row_out = list(row)
            
            # apply drift/transformation (e.g. constant translation offset + small noise)
            noise = np.random.normal(0, 0.05, 3) # 5cm noise
            offset = np.array([2.0, -1.5, 5.0]) # large pure offset
            
            p_old = np.array([float(row[1]), float(row[2]), float(row[3])])
            p_new = p_old + offset + noise
            
            row_out[1] = str(p_new[0])
            row_out[2] = str(p_new[1])
            row_out[3] = str(p_new[2])
            
            writer.writerow(row_out)

if __name__ == '__main__':
    generate_dummy(sys.argv[1], sys.argv[2])
