[TOC]

---

## I. Basics

### 1. Concept

- Schema: Defines attributes/columns, data types, and constraints. Also known as metadata.
- Instance: the data stored in a relation at a given time, subject to its schema.
- Attributes (columns) have distinct names. Each cell holds a single atomic value in **first normal form**.
- Tuple/Row


??? bug "Why do these tables violate the relational model?"

    - The attribute is not of **atomic type**.

    | first text | last text | addr address          |
    | ---------- | --------- | --------------------- |
    | wei        | jones     | (84, 'Maple', 54704)  |
    | apurva     | lee       | (22, 'High', 76425)   |
    | sara       | manning   | (75, 'Hearst', 94720) |

    - Attribute **names** must be unique within a relation.

    | num integer | street text | num integer |
    | ----------- | ----------- | ----------- |
    | 84          | Maple Ave   | 54704       |
    | 22          | High Street | 76425       |
    | 75          | Hearst Ave  | 94720       |

### 2. Advantages and disadvantages

| Advantages | Disadvantages |
| ----------------------------------------- | --------- |
| Declarative language: Users only need to specify **what they want to achieve**, without having to explain **how the results should be calculated**. | It’s not Turing-complete. |
| Rich functions | Inconsistent implementation efficiency |
| Supported by almost all **relational database management systems** |           |

### 3. Sublanguage

| Type | Purpose | Object of operation |
| -------------------------------------------------- | -------------- | -------- |
| **Data Definition Language (DDL)** | Define the database structure | schema   |
| **Data Manipulation Language (DML)** | Operational data | data     |

!!! example "Differences"

    DDL defines:

    - Table structure
    - Data Types
    - Primary key

    ```sql
    CREATE TABLE Sailors (
      sid INTEGER,
      sname CHAR(20),
      rating INTEGER,
      age FLOAT,
      PRIMARY KEY (sid)
    );
    ```

    DML is used for adding, deleting, querying, and modifying data:

    ```sql
    SELECT *
    FROM Sailors
    WHERE age = 27;

    INSERT INTO Sailors
    VALUES (1, 'Fred', 7, 22);

    UPDATE Sailors
    SET rating = 8
    WHERE sid = 1;

    DELETE FROM Sailors
    WHERE sid = 1;
    ```

---

## II. Primary Key/Foreign Key

### 1. Primary key

A **primary key** **uniquely identifies a row** in a table. When **one column is insufficient**, use **a combination of columns**.

A sailor can **reserve multiple boats**. Therefore, the identity of “sid” is not unique; one boat can be reserved by **different people**. There will be **many reservation records** on the same day.

### 2. Foreign key

**Foreign Key** is a type of **constraint** that is used to establish a relationship between two tables, ensuring **referential integrity**.

| Characteristics | Meaning |
| -------------- | ---------------------------- |
| Foreign keys need not be unique | Several rows can refer to the same parent row. |
| Foreign keys do not necessarily have the same name. | The name of the foreign key column does not have to be the same as the name of the primary key column. |

```sql
CREATE TABLE Sailors (
  sid INTEGER,
  sname CHAR(20),
  rating INTEGER,
  age FLOAT,
  PRIMARY KEY (sid)
);
```

```sql
CREATE TABLE Reserves (
  sid INTEGER,
  bid INTEGER,
  day DATE,
  PRIMARY KEY (sid, bid, day),
  FOREIGN KEY (sid2) REFERENCES Sailors
);
```

Indicates: `Reserves.sid2 → Sailors.sid` (foreign keys can have different names).

| sid  | bid  | day  |
| ---- | ---- | ---- |
| 1    | 102  | 9/12 |
| 2    | 102  | 9/13 |

| sid  | sname |
| ---- | ----- |
| 1    | Fred  |
| 2    | Jim   |

If inserted:

| sid  | bid  | day  |
| ---- | ---- | ---- |
| 10   | 102  | 9/12 |

But in the Sailors settings, there is no entry for **sid=10**.

An error will be reported by the database:

```
Foreign key constraint violation
```

---

## III. Single-table query

!!! dangerous
	The order of SQL query results is uncertain.

**Execution order:**

```mermaid
flowchart LR
    A[FROM <br/> READ TABLE] --> B[WHERE<br/> Filter Row]
    B --> C[GROUP BY<br/> grouping]
    C --> D[With <br/> filter group]
    D --> E["SELECT <br/>: Selected output columns"]
    E --> F[ORDER BY<br/> sorting]
    F --> G[LIMIT<br/> Limit the number of results]
```

```sqlite
SELECT [DISTINCT] <column expression list>
FROM <single table>
[WHERE <predicate>]
[GROUP BY <column list>
[HAVING <predicate>]]
[ORDER BY <column list>]
[LIMIT <integer>];
```

### 1. `FROM`

Tables and Aliases

```sql
SELECT S.name, S.gpa
FROM Students AS S
WHERE S.dept = 'CS';
```

Function:

- `S` is the **table alias**.
- Convenient columns for reference:

```
S.name
S.gpa
```

### 2. `WHERE`

```sql
SELECT S.name, S.gpa
FROM Students S
WHERE S.dept = 'CS';
```

Function: Delete rows that do not meet the conditions.

```sql
SELECT *
FROM Sailors
WHERE sname LIKE 'B_%';
```

| Symbols | Meaning |
| ---- | ------------ |
| =    | equal |
| <>   | No waiting required |
| LIKE | Pattern matching |
| %    | Characters of any length |
| _    | A single character |

#### (1) NULL

NULL indicates an unknown value. In SQL: $x = NULL → NULL$

WHERE only retains TRUE. **FALSE and NULL will be filtered out.**

To determine whether a value is NULL, you need to use:

```sql
IS NULL
IS NOT NULL
```

```sql
SELECT *
FROM Person
WHERE age IS NULL;
```

!!! tip "Aggregation function and `NULL`"

    Aggregation function `SUM/AVG/MIN/MAX` will ignore NULL values.

    - Only `COUNT(column)` non-NULL values are counted.

    - `COUNT(*)` statistics for all rows

### 3. `GROUP BY`

```sql
SELECT S.dept, AVG(S.gpa)
FROM Students S
GROUP BY S.dept;
```

Function: Group by columns, and perform aggregate functions on each group.

| dept | avg_gpa |
| ---- | ------- |
| CS   | 3.7     |
| Math | 3.3     |

!!! tip "Important rules"
    If `GROUP BY X` is used:


    Only one item can appear in the SELECT section.

    1. X

    2. Aggregation functions

    Otherwise, the SQL statement is invalid.

### 4. `HAVING`

```sql
SELECT S.dept, AVG(S.gpa)
FROM Students S
GROUP BY S.dept
HAVING COUNT(*) > 2;
```

Function: Delete groups that do not meet the criteria.

| phrases | Purpose |
| ------ | --------------------- |
| WHERE  | Filter row → Normal column condition |
| HAVING | Filter Group → Aggregation Function Conditions |

### 5. `SELECT`

```sql
SELECT AVG(S.gpa)
FROM Students S
WHERE S.dept = 'CS';
```

Function: Only outputs the columns from the SELECT statement.

!!! note "Common aggregation functions"

    | Functions | Purpose |
    | ----- | ---- |
    | COUNT | quantity |
    | AVG   | average |
    | SUM   | Summation |
    | MAX   | maximum |
    | MIN   | minimum |

### 6. `DISTINCT`

```sql
SELECT DISTINCT S.name, S.gpa
FROM Students S
WHERE S.dept = 'CS';
```

Function: Delete duplicate rows.

### 7. `ORDER BY`

```sql
SELECT S.name, S.gpa, S.age*2 AS a2
FROM Students S
WHERE S.dept = 'CS'
ORDER BY S.gpa, S.name, a2;
```

Sorting rules:

1. First, press `gpa`.
2. If it’s the same, press `name`.
3. Press `a2` again.

Calculation column: `S.age*2 AS a2`

Indicates: Calculate age*2 and name it a2.

!!! tip "Ascending / Descending"

    ```sql
    ORDER BY S.gpa DESC, S.name ASC;
    ```

    | Keyword | Meaning |
    | ------ | ------------ |
    | ASC    | Ascending order (default) |
    | DESC   | Decreasing order |

### 8. `LIMIT`

```sql
SELECT S.name, S.gpa
FROM Students S
WHERE S.dept = 'CS'
ORDER BY S.gpa DESC
LIMIT 3;
```

Function: Only displays the 3 students with the highest GPA.

---

## IV. Multi-table query

### 1. `CROSS JOIN`

`CROSS JOIN` will combine each row from the two tables.

Suppose courses has 3 rows and enrollment has 2 rows

Result: 3 × 2 = 6 rows

```sql
SELECT *
FROM courses, enrollment;
```

### 2. `INNER JOIN`

```sql
SELECT S.sid
FROM Sailors S, Reserves R
WHERE S.sid = R.sid; -- Find the sailors who have reserved boats
```

First, calculate the Cartesian product, resulting in a total of $S\times R$ rows. Then, only the rows that meet the criteria will be retained.

This is actually **INNER JOIN** in its equivalent notation:

```sql
SELECT S.sid
FROM Sailors S
JOIN Reserves R
ON S.sid = R.sid;
```

!!! danger "NATURAL JOIN"

	`NATURAL JOIN` = `INNER JOIN` + **Automatic matching of columns with the same name**

	But after the structure of the table in the project changes, using `NATURAL JOIN` can be very dangerous.

---

### 3. `OUTER JOIN`

**Outer Join** retains the **unmatched rows** on top of the regular join process. In a regular `INNER JOIN`, only the **matching rows** are retained.

There are three types of Outer Join:

| Type | Meaning |
| ---------------- | -------------- |
| LEFT OUTER JOIN  | Keep every row from the left table |
| RIGHT OUTER JOIN | Keep every row from the right table |
| FULL OUTER JOIN  | Keep all rows on both sides |

#### (1) LEFT OUTER JOIN

```sql
SELECT S.sid, R.bid
FROM Sailors S
LEFT JOIN Reserves R
ON S.sid = R.sid;
```

Meaning:

- All `Sailors` will appear
- If the boat has not been reserved, then `R.bid = NULL`


!!! example

    Sailors

    | sid  | sname |
    | ---- | ----- |
    | 1    | Bob   |
    | 2    | Alice |
    | 3    | Tom   |

    Reserves

    | sid  | bid  |
    | ---- | ---- |
    | 1    | 101  |

    Result:

    | sid  | bid  |
    | ---- | ---- |
    | 1    | 101  |
    | 2    | NULL |
    | 3    | NULL |

#### (2) RIGHT OUTER JOIN

```sql
SELECT S.sid, R.bid
FROM Sailors S
RIGHT JOIN Reserves R
ON S.sid = R.sid;
```

Meaning:

- Reserve all rows in the **Reserves** table.
- If there are no matching parts for the sailor, set the corresponding field to NULL.

#### (3) FULL OUTER JOIN

```sql
SELECT S.sid, R.bid
FROM Sailors S
FULL JOIN Reserves R
ON S.sid = R.sid;
```

Meaning:

- Retain **all rows of both tables**.
- Fill in NULL for parts that do not match.

---

### 4. `SELF JOIN`

It means using the same table twice, but **different aliases** must be used. Otherwise, the SQL query won’t be able to distinguish between them.

```sql
SELECT S1.sname, S2.sname
FROM Sailors S1, Sailors S2
WHERE S1.age = S2.age
AND S1.sid < S2.sid;
```

----

### 5. `UNION/UNION ALL`

- `UNION` will be processed with **DISTINCT** options.
- `UNION ALL` **Will not remove duplicates**, just simply concatenate the results together.

???+ example

    Students_CS

    | name  |
    | ----- |
    | Alice |
    | Bob   |

    Students_Math

    | name |
    | ---- |
    | Bob  |
    | Tom  |

    `UNION` Results:

    | name  |
    | ----- |
    | Alice |
    | Bob   |
    | Tom   |

    `UNION ALL` Results:

    | name  |
    | ----- |
    | Alice |
    | Bob   |
    | Bob   |
    | Tom   |


| Characteristics | UNION    | UNION ALL |
| -------- | -------- | --------- |
| Remove duplicates | will | It won’t happen. |
| Execution speed | Slow | Faster |
| Essence | DISTINCT | CONCAT    |

The database needs **sorting or hashing to remove duplicates**, which makes the process slower.

---

### 6. `INTERSECT`

Question: Find those who have subscribed to both red and green services.

❌ Logic:

```sql
WHERE B.color='red' AND B.color='green'
```

It’s impossible: **a single ship cannot be both red and green at the same time**. We need to think differently.

Correct spelling:

```sql
SELECT R.sid
FROM Boats B, Reserves R
WHERE R.bid = B.bid
AND B.color = 'red'

INTERSECT

SELECT R.sid
FROM Boats B, Reserves R
WHERE R.bid = B.bid
AND B.color = 'green';
```

---

## V. Subquery

### 1. `IN`

```sql
-- Seeking a sailor who has reserved a boat numbered 102.
SELECT S.sname
FROM Sailors S
WHERE S.sid IN (
    SELECT R.sid
    FROM Reserves R
    WHERE R.bid = 102
);
```

### 2. `NOT IN`

```sql
-- I’m looking for sailors who haven’t reserved the boat 103.
SELECT S.sname
FROM Sailors S
WHERE S.sid NOT IN (
    SELECT R.sid
    FROM Reserves R
    WHERE R.bid = 103
);
```

### 3. `EXISTS`

`EXISTS` determines whether the **subquery returns at least one row**. If the subquery returns any rows → TRUE

### 4. Correlated Subqueries

✳This is the **most important concept** in subqueries.

```sql
-- Seeking sailors who have reserved the boat 102.
SELECT S.sname
FROM Sailors S
WHERE EXISTS (
    SELECT *
    FROM Reserves R
    WHERE R.bid = 102
    AND S.sid = R.sid
);
```

`S.sid` comes from the **outer query**. Logically, the subquery is evaluated for each outer row. The optimizer may choose an equivalent plan that avoids running it repeatedly.

------

### 5. `ANY / ALL`

- `>ANY`: Greater than a certain element in the set
- `>ALL`: Greater than all elements in the set

```sql
-- Find a rating > Some Popeye’s sailor.
SELECT *
FROM Sailors S
WHERE S.rating > ANY (
    SELECT S2.rating
    FROM Sailors S2
    WHERE S2.sname = 'Popeye'
);
```

---

## VI. View

### 1. `VIEW`

**View** in SQL essentially refers to: **a query that is stored for later use**.

It looks like a table, but in reality, it **does not store any data**. It’s just a definition of a query.

```sql
CREATE VIEW Redcount AS
SELECT B.bid, COUNT(*) AS scount
FROM Boats2 B, Reserves2 R
WHERE R.bid = B.bid
AND B.color = 'red'
GROUP BY B.bid;
```

- Simplify SQL queries
- Security controls
- Logical abstraction

### 2. `WITH`

```sql
WITH Reds AS (
    SELECT bid, COUNT(*)
    FROM Boats2 B, Reserves2 R
    WHERE R.bid = B.bid
    GROUP BY bid
)
SELECT *
FROM Reds;
```

|          | View        | WITH     |
| -------- | ----------- | -------- |
| Lifecycle | permanent | The current query |
| Creation methods | CREATE VIEW | WITH     |
| Use | Used for a long time | Temporary query |
