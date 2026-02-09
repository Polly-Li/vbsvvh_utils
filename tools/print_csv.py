import argparse
from utils.common_utils import csv_to_arr, print_table

def main(file):
    arr = csv_to_arr(file)
    arr_temp = [arr[0]]
    for i in arr[1:]:
        if i[1]=="best_epoch":arr_temp.append(i)
    arr = arr_temp
    print_table(arr[1:],arr[0])

if __name__=="__main__":
    
    parser = argparse.ArgumentParser(description='print out a csv nicely')
    parser.add_argument("input", help = "input root file")

    args = parser.parse_args()
    main(args.input)
