请大家在下面四个题目中任选 1 题完成（可以完成多个题目），编程语言不限。
请每位同学提交：
1、一个 word 文件，其中注明所选题目，设计算法的求解思路（例如遗传算法，
说明染色体编码、杂交和变异是如何操作等），以及最终的解结构，和目标函
数值（例如第一题的全部路程长度数值）
2、全部算法源代码
注意提交日期：2026-7-3 日，通过 canvas 提交，全部文件打包成一个压缩包，
便于提交。

Problem 1: TSP

There are a set of customers, and a postman. This postman starts from node (0,0), and 
try visit some customers. 

Suppose there is a road between each pair of nodes. The distance between each pair of 
two nodes is the Euclidean distance of such two nodes (you reserve to 0.01 precision, 
for example, if the distance between x and y are 12.08931, you use 12.08，注意不
要四舍五入，直接截断丢弃第三位小数以及后续数值).

The problem is to design the shortest route (visiting sequence to customers) for this 
postman, such that:

1\ Among customers No 5, 11, 15, 20, 24, 33, 38, 39, 40, the postman only needs 
visit at least three nodes of them. For example, if he visits 5 and 11 and 20 then (15, 
24, 33, 38, 39, 40) can be ignored.

2\ for other customers, each one must be visited. 

The locations of each customer can be seen in excel file.

You should give the route of postman and the totally distance. For example, you can 
give the route as following format: 

(0,0)-customer 2-customer 5-customer 7- … …- customer 39- (0,0)
Total travel distance is *****. 

You are encouraged to use greedy algorithms, or GA, or VNS, or DP, or TS, or branch-and-bound, Column Generation, etc.

Problem 2: job scheduling problem.

The production line has 8 machines, and 28 jobs are ready to be processed. The process time of each job to the machine is given as follows, the number in the table is the process time of each job on each machine: 

|  | machine1 | machine2 | machine3 | machine4 | machine5 | machine6 | machine7 | machine8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Job1 | 22 | 16 | 15 | 4 | 15 | 5 | 17 | 22 |
| Job2 | 9 | 9 | 15 | 3 | 21 | 40 | 16 | 2 |
| Job3 | 15 | 15 | 19 | 30 | 22 | 15 | 17 | 8 |
| Job4 | 40 | 33 | 16 | 1 | 21 | 21 | 7 | 9 |
| Job5 | 14 | 28 | 3 | 12 | 12 | 17 | 8 | 21 |
| Job6 | 7 | 18 | 39 | 11 | 10 | 23 | 13 | 19 |
| Job7 | 18 | 19 | 20 | 50 | 29 | 16 | 9 | 10 |
| Job8 | 8 | 32 | 32 | 16 | 1 | 12 | 8 | 5 |
| Job9 | 23 | 42 | 14 | 18 | 43 | 3 | 27 | 5 |
| Job10 | 9 | 17 | 27 | 45 | 12 | 11 | 8 | 61 |
| Job11 | 21 | 15 | 2 | 2 | 2 | 13 | 17 | 29 |
| Job12 | 8 | 8 | 12 | 12 | 12 | 16 | 16 | 16 |
| Job13 | 7 | 7 | 27 | 7 | 71 | 17 | 19 | 9 |
| Job14 | 11 | 11 | 11 | 12 | 33 | 33 | 11 | 11 |
| Job15 | 19 | 5 | 5 | 5 | 7 | 8 | 21 | 21 |
| Job16 | 21 | 12 | 11 | 3 | 3 | 3 | 5 | 5 |
| Job17 | 7 | 9 | 4 | 4 | 12 | 12 | 16 | 16 |
| Job18 | 8 | 11 | 11 | 8 | 8 | 1 | 1 | 1 |
| Job19 | 11 | 22 | 22 | 33 | 33 | 11 | 11 | 22 |
| Job20 | 11 | 35 | 33 | 18 | 6 | 6 | 6 | 2 |
| Job21 | 2 | 26 | 33 | 1 | 15 | 51 | 22 | 2 |
| Job22 | 15 | 15 | 15 | 5 | 5 | 5 | 5 | 9 |
| Job23 | 4 | 2 | 19 | 2 | 2 | 2 | 19 | 2 |
| Job24 | 18 | 18 | 17 | 2 | 2 | 22 | 38 | 3 |
| Job25 | 8 | 9 | 9 | 29 | 1 | 1 | 1 | 22 |
| Job26 | 50 | 1 | 19 | 5 | 2 | 1 | 44 | 8 |
| Job27 | 35 | 7 | 7 | 12 | 12 | 35 | 1 | 5 |
| Job28 | 22 | 1 | 1 | 29 | 11 | 29 | 41 | 17 |

We suppose: 
each machine can process one job at one time. The process of each job at each machine cannot be spitted. 
Each job has to be processed along machines based on sequence 1,2,3,,,8 (for example, any job cannot be processed on machine 2 before machine 1, it cannot be processed on machine 3 before machines 1 or 2).
You need give a process sequence of jobs, such that can minimize the final complete time (at last machine) of last job.
Important constraint: Any job in the set {1, 2, 3, 4, 5} cannot be processed after any job in the set {11, 22, 23, 24, 25, 28}. For example, it is not allowed for job 2 to be processed after job 22.
重要约束：工件集合{1,2,3,4,5} 里面的任何一个工件，都不能在工件{11,22,23,24,25, 28} 之后生产。例如，工件 2 在 22 之后生产是不被允许的。
This process sequence cannot be changed along all the machines. For example, once the sequence is 1-2-3-…-27-28, then, for each machine, the job 1 is processed first, then job 2,…, and job28 is the last process job on each machine.

Problem 3: two-depot vehicle routing problem.

There are two depots No 1 and No2 depot, 6 and 9 vehicles are located at No 1 and No 
2 depot, respectively. The location of two depots are (0,0) and (80, 80). Each vehicle 
has a capacity of 100.

There are a set of 50 customers to be serviced by vehicles, each of customers must be 
visited by a vehicle exactly once. Suppose there is a road between each pair of nodes 
(depots, customers). The distance between each pair of two nodes is the Euclidean 
distance of such two nodes (you reserve to 0.01 precision, for example, if the distance 
between x and y are 12.08931, you use 12.08，注意不要四舍五入，直接截断丢弃
第三位小数以及后续数值). 

The cost of each vehicle equals:
the total traveling distances of this vehicle + 500. For example, if the traveling 
distances of this vehicle is 409, then the total cost is 909 for this vehicle. 
If the vehicle is not used (stay in depot and not visit any customer node), the cost 
of this vehicle is zero.

The problem is to design the route (visiting sequence to customers) for each vehicle, if 
it is used. 

Note you may only use a part of vehicles, not all the vehicles have to be used, so that: 
the customer demands of each vehicle route should not be larger than the vehicle 
capacity, and each vehicle starts from and ends at its depot.

You should give the route of each vehicle that are selected to be used, and the totally 
distance and cost of all vehicles. For example, you can give the route as following
format: 

Route 1: depot1-customer 2-customer 5-customer 10-depot 1. 
Route 2: depot2-customer 4-customer 7-customer 11- customer 22 -depot 2. 
… …
All travel distance above vehicles are *****, the total cost of this solution is: ****. 

The information of all customers can be seen in excel file.

You are encouraged to use greedy algorithms, or GA, or VNS, or TS, or branch-and-bound. etc.

Problem 4: one-depot vehicle routing problem.

All the information and requirements are the same with problem 3, expect that there is 
only one depot (80, 80) and all 15 vehicles start from and end at this depot.