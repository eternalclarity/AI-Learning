from collections import Counter

l = ['apple', 'banana', 'cherry', 'apple', 'apple', 'banana']

d = Counter(l)

count_apple = d['apple']
print(count_apple)

count_banana = d['banana']
print(count_banana)