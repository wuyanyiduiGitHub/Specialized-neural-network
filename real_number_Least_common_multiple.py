from typing import List
from math import gcd
from functools import reduce

# for i in List(number_list)
#     a=i
#     b=1

def get_l_common_multiple(number_list):
    result = reduce(gcd,number_list)
    return result
if __name__ == '__main__':
    number_list = map(int,input().split())

    lcm=get_l_common_multiple(number_list)
    print(f'lcm={lcm}')