# Results

Corpus: 27 PEP documents. Questions: 42 (37 answerable, 5 unanswerable). Generator: `extractive`. Faithfulness judge: `lexical`. Seed: 13.

Column guide: hit@1 / hit@k = a chunk from the gold PEP is ranked first / in the top k; mrr = mean reciprocal rank of the first gold chunk; evidence@k = a retrieved gold-PEP chunk contains every answer keyword; answer_acc = answerable questions answered with all keywords; abstain_unans = unanswerable questions correctly refused; overall_acc = correct over all questions; faithfulness = share of answer sentences supported by their cited chunk; judge_catch = share of injected hallucinations (number, identifier, word swap) the judge flags; judge_catch_neg = same for injected negations.

## 1. Retriever x chunk size (plain tokenizer, k=5, abstain=0.5)

| config | n_chunks | hit@1 | hit@k | mrr | evidence@k | answer_acc | abstain_unans | overall_acc | faithfulness | judge_catch | judge_catch_neg | p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25-c100-k5-a0.5 | 1661 | 0.89 | 0.95 | 0.91 | 0.86 | 0.54 | 1.00 | 0.60 | 1.00 | 0.24 | 0.85 | 0.50 |
| bm25-c200-k5-a0.5 | 1002 | 0.86 | 0.97 | 0.91 | 0.89 | 0.57 | 1.00 | 0.62 | 1.00 | 0.30 | 0.85 | 0.80 |
| bm25-c400-k5-a0.5 | 720 | 0.86 | 0.95 | 0.91 | 0.89 | 0.54 | 1.00 | 0.60 | 1.00 | 0.33 | 0.84 | 1.00 |
| tfidf-c100-k5-a0.5 | 1661 | 0.92 | 0.97 | 0.93 | 0.89 | 0.49 | 1.00 | 0.55 | 1.00 | 0.26 | 0.81 | 1.10 |
| tfidf-c200-k5-a0.5 | 1002 | 0.89 | 0.97 | 0.92 | 0.92 | 0.54 | 1.00 | 0.60 | 1.00 | 0.28 | 0.76 | 1.30 |
| tfidf-c400-k5-a0.5 | 720 | 0.84 | 0.97 | 0.90 | 0.89 | 0.49 | 1.00 | 0.55 | 1.00 | 0.29 | 0.83 | 1.30 |
| hybrid-c100-k5-a0.5 | 1661 | 0.92 | 0.97 | 0.94 | 0.86 | 0.54 | 1.00 | 0.60 | 1.00 | 0.23 | 0.84 | 1.20 |
| hybrid-c200-k5-a0.5 | 1002 | 0.89 | 0.97 | 0.93 | 0.92 | 0.57 | 1.00 | 0.62 | 1.00 | 0.30 | 0.85 | 1.40 |
| hybrid-c400-k5-a0.5 | 720 | 0.89 | 0.97 | 0.93 | 0.92 | 0.54 | 1.00 | 0.60 | 1.00 | 0.33 | 0.84 | 1.50 |

## 2. Tokenizer fixes (chunk=200, k=5, abstain=0.5)

| config | n_chunks | hit@1 | hit@k | mrr | evidence@k | answer_acc | abstain_unans | overall_acc | faithfulness | judge_catch | judge_catch_neg | p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25-c200-k5-a0.5 | 1002 | 0.86 | 0.97 | 0.91 | 0.89 | 0.57 | 1.00 | 0.62 | 1.00 | 0.30 | 0.85 | 0.80 |
| bm25-c200-k5+sym-a0.5 | 1002 | 0.89 | 1.00 | 0.93 | 0.89 | 0.57 | 1.00 | 0.62 | 1.00 | 0.28 | 0.85 | 0.80 |
| bm25-c200-k5+stem-a0.5 | 1002 | 0.92 | 0.97 | 0.93 | 0.95 | 0.65 | 0.80 | 0.67 | 1.00 | 0.42 | 0.76 | 0.90 |
| bm25-c200-k5+sym+stem-a0.5 | 1002 | 0.95 | 1.00 | 0.96 | 0.95 | 0.68 | 0.80 | 0.69 | 1.00 | 0.42 | 0.75 | 0.90 |
| tfidf-c200-k5-a0.5 | 1002 | 0.89 | 0.97 | 0.92 | 0.92 | 0.54 | 1.00 | 0.60 | 1.00 | 0.28 | 0.76 | 1.30 |
| tfidf-c200-k5+sym-a0.5 | 1002 | 0.92 | 1.00 | 0.95 | 0.92 | 0.57 | 1.00 | 0.62 | 1.00 | 0.28 | 0.78 | 1.20 |
| tfidf-c200-k5+stem-a0.5 | 1002 | 0.95 | 0.95 | 0.95 | 0.89 | 0.59 | 0.80 | 0.62 | 1.00 | 0.40 | 0.84 | 1.20 |
| tfidf-c200-k5+sym+stem-a0.5 | 1002 | 0.97 | 0.97 | 0.97 | 0.92 | 0.65 | 0.80 | 0.67 | 1.00 | 0.39 | 0.80 | 1.30 |
| hybrid-c200-k5-a0.5 | 1002 | 0.89 | 0.97 | 0.93 | 0.92 | 0.57 | 1.00 | 0.62 | 1.00 | 0.30 | 0.85 | 1.40 |
| hybrid-c200-k5+sym-a0.5 | 1002 | 0.92 | 1.00 | 0.95 | 0.92 | 0.57 | 1.00 | 0.62 | 1.00 | 0.28 | 0.85 | 1.40 |
| hybrid-c200-k5+stem-a0.5 | 1002 | 0.95 | 0.95 | 0.95 | 0.95 | 0.68 | 0.80 | 0.69 | 1.00 | 0.42 | 0.76 | 1.50 |
| hybrid-c200-k5+sym+stem-a0.5 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.68 | 0.80 | 0.69 | 1.00 | 0.40 | 0.79 | 1.60 |

## 3. How many chunks to retrieve (hybrid, +sym+stem, abstain=0.5)

| config | n_chunks | hit@1 | hit@k | mrr | evidence@k | answer_acc | abstain_unans | overall_acc | faithfulness | judge_catch | judge_catch_neg | p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid-c200-k1+sym+stem-a0.5 | 1002 | 0.97 | 0.97 | 0.97 | 0.73 | 0.59 | 0.80 | 0.62 | 1.00 | 0.38 | 0.88 | 0.90 |
| hybrid-c200-k3+sym+stem-a0.5 | 1002 | 0.97 | 0.97 | 0.97 | 0.86 | 0.65 | 0.80 | 0.67 | 1.00 | 0.40 | 0.79 | 1.30 |
| hybrid-c200-k5+sym+stem-a0.5 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.68 | 0.80 | 0.69 | 1.00 | 0.40 | 0.79 | 1.60 |
| hybrid-c200-k10+sym+stem-a0.5 | 1002 | 0.97 | 1.00 | 0.98 | 0.97 | 0.68 | 0.80 | 0.69 | 1.00 | 0.40 | 0.79 | 2.30 |

## 4. Abstention threshold trade-off (hybrid, +sym+stem, k=5)

| config | n_chunks | hit@1 | hit@k | mrr | evidence@k | answer_acc | abstain_unans | overall_acc | faithfulness | judge_catch | judge_catch_neg | p50_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid-c200-k5+sym+stem-a0 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.73 | 0.00 | 0.64 | 1.00 | 0.34 | 0.72 | 1.60 |
| hybrid-c200-k5+sym+stem-a0.3 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.73 | 0.20 | 0.67 | 1.00 | 0.35 | 0.71 | 1.60 |
| hybrid-c200-k5+sym+stem-a0.35 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.73 | 0.60 | 0.71 | 1.00 | 0.38 | 0.72 | 1.60 |
| hybrid-c200-k5+sym+stem-a0.4 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.68 | 0.80 | 0.69 | 1.00 | 0.35 | 0.73 | 1.60 |
| hybrid-c200-k5+sym+stem-a0.45 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.68 | 0.80 | 0.69 | 1.00 | 0.38 | 0.76 | 1.60 |
| hybrid-c200-k5+sym+stem-a0.5 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.68 | 0.80 | 0.69 | 1.00 | 0.40 | 0.79 | 1.60 |
| hybrid-c200-k5+sym+stem-a0.6 | 1002 | 0.97 | 0.97 | 0.97 | 0.95 | 0.62 | 1.00 | 0.67 | 1.00 | 0.42 | 0.80 | 1.60 |

## Best configuration: `hybrid-c200-k5+sym+stem-a0.35`

Chosen by overall_acc (then answer_acc, hit@1). Note: thresholds were picked on this same question set, so treat these as dev-set numbers.

| type | n | hit@k | correct |
|---|---|---|---|
| confusable | 4 | 0.75 | 0.75 |
| factoid | 26 | 1.00 | 0.77 |
| paraphrase | 7 | 1.00 | 0.57 |
| unanswerable | 5 | n/a | 0.60 |

### Faithfulness-judge sanity check (hallucinations injected into this config's answers)

| injected error | n | caught (default judge) | caught (strict judge) |
|---|---|---|---|
| number | 8 | 1.00 | 1.00 |
| identifier | 8 | 1.00 | 1.00 |
| word_swap | 36 | 0.11 | 0.94 |
| negation | 25 | 0.72 | 0.72 |
| none (clean answers flagged = false alarms) | 38 | 0.00 | 0.00 |

### Every failure in `hybrid-c200-k5+sym+stem-a0.35`

- **q07** [paraphrase] right PEP retrieved, wrong sentence chosen. Q: What is the nickname people use for the := operator?
  A: PEP 572 (Assignment Expressions): The := operator may be used directly in a positional function call argument; however it is invalid directly in a keyword argument. [pep-0572#16] PEP 572 (Assignment Expressions): If := binds as loosely as = does, this would capture the result of the comparison (gene
- **q10** [factoid] right PEP retrieved, wrong sentence chosen. Q: Which dunder method implements the @ matrix multiplication operator?
  A: PEP 465 (A dedicated infix operator for matrix multiplication): The developers of the following projects have expressed an intention to implement @ on their array-like types using the above semantics: [pep-0465#37] PEP 465 (A dedicated infix operator for matrix multiplication): This PEP proposes a n
- **q17** [factoid] right PEP retrieved, wrong sentence chosen. Q: What is the syntax chosen for conditional expressions?
  A: PEP 308 (Conditional Expressions): Previous community efforts to add a conditional expression were stymied by a lack of consensus on the best syntax. [pep-0308#1] PEP 308 (Conditional Expressions): The decision was validated by reviewing how the syntax fared when applied throughout the standard libr
- **q18** [factoid] right PEP retrieved, wrong sentence chosen. Q: What two arguments does a WSGI application callable receive?
  A: PEP 3333 (Python Web Server Gateway Interface v1.0.1): The callable **must** return an iterable object, and **must not** perform any data transmission until and unless the server/gateway actually receives the iterable as a return value from the application. [pep-3333#66] PEP 3333 (Python Web Server 
- **q21** [factoid] right PEP retrieved, wrong sentence chosen. Q: Which environment variable disables the extra position information in tracebacks?
  A: PEP 657 (Include Fine Grained Error Locations in Tracebacks): If any of these methods are used, the Python compiler will **not** populate code objects with the new information (None will be used instead) and any unmarshalled code objects that contain the extra information will have it stripped away 
- **q24** [paraphrase] abstained (coverage 0.303). Q: Why was the @ decorator syntax nicknamed after a dessert?
  A: I don't know based on the provided documents.
- **q25** [factoid] right PEP retrieved, wrong sentence chosen. Q: Which method must an object define to be awaitable, apart from being a native coroutine?
  A: PEP 492 (Coroutines with async and await syntax): 1. *Native coroutine* objects do not implement __iter__ and __next__ methods. [pep-0492#22] PEP 492 (Coroutines with async and await syntax): Coroutine object Either *native coroutine* object or *generator-based coroutine* object. [pep-0492#28]
- **q27** [factoid] right PEP retrieved, wrong sentence chosen. Q: Which Java logging package influenced the design of Python's logging module?
  A: PEP 282 (A Logging System): * java.util.logging in JDK 1.4 (a.k.a. [pep-0282#3] PEP 282 (A Logging System): This proposal was put together after having studied the following logging packages: [pep-0282#3]
- **q30** [confusable] gold PEP not retrieved. Q: Which PEP lets you write list[int] instead of typing.List[int]?
  A: PEP 604 (Allow writing union types as X | Y): # Instead of # def f(list: List[Union[int, str]], param: Optional[int]) -> Union[float, str] def f(list: List[int | str], param: int | None) -> float | str: pass [pep-0604#5] PEP 604 (Allow writing union types as X | Y): With this new operator, it is pos
- **q34** [paraphrase] right PEP retrieved, wrong sentence chosen. Q: When does a case block match everything regardless of the subject?
  A: PEP 634 (Structural Pattern Matching: Specification): The resulting subject value is then used to select the first case block whose patterns succeeds matching it *and* whose guard condition (if present) is "truthy". [pep-0634#6] PEP 634 (Structural Pattern Matching: Specification): If no case blocks
- **q41** [unanswerable] answered an unanswerable question. Q: What is the maximum recursion depth set by default in CPython?
  A: PEP 701 (Syntactic formalization of f-strings): situation, as the CPython implementation already imposes several limits all over the place, including a limit on the nesting depth of parentheses and brackets, a limit on the nesting of the blocks, a limit in the number of branches in if statements, a 
- **q42** [unanswerable] answered an unanswerable question. Q: Which version of NumPy first supported the @ operator on ndarrays?
  A: PEP 465 (A dedicated infix operator for matrix multiplication): For numpy.ndarray objects, * performs elementwise multiplication, and matrix multiplication must use a function call (numpy.dot). [pep-0465#8] PEP 465 (A dedicated infix operator for matrix multiplication): Writing code using numpy.ndar
