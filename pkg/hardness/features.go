package hardness

import (
	"strings"
	"unicode"
)

// Features captures structural, symbolic, and constraint signals extracted from a prompt
// in a single zero-regex pass.
type Features struct {
	CharCount        int     `json:"char_count"`
	WordCount        int     `json:"word_count"`
	EstimatedTokens  int     `json:"estimated_tokens"`
	ConstraintHits   int     `json:"constraint_hits"`
	SymbolicHits     int     `json:"symbolic_hits"`
	CodeHits         int     `json:"code_hits"`
	MaxNestingDepth  int     `json:"max_nesting_depth"`
	SentenceCount    int     `json:"sentence_count"`
	QuestionCount    int     `json:"question_count"`
	TrivialMatch     bool    `json:"trivial_match"`
	ConstraintScore  float64 `json:"constraint_score"`
	SymbolicScore    float64 `json:"symbolic_score"`
	StructuralScore  float64 `json:"structural_score"`
	TrivialPrior     float64 `json:"trivial_prior"`
	ContextBoost     float64 `json:"context_boost"`
	ProbeEntropy     float64 `json:"probe_entropy"`
	ProbeUsed        bool    `json:"probe_used"`
}

var constraintPhrases = []string{
	"prove that", "prove ", "proof", "derive ", "show all", "step by step",
	"modulo", "mod ", "divisible", "remainder", "prime", "recurrence", "closed form",
	"complexity", "o(n)", "o(log n)", "o(n log n)", "o(1)", "o(n^2)",
	"subject to", "if and only if", "iff", "for all", "for every", "there exists",
	"invariant", "induction", "contradiction", "bijection", "eigenvalue",
	"optimize", "minimize", "maximize", "minimum possible", "maximum possible",
	"verify", "constraint", "edge case", "concurrent", "deadlock", "race condition",
	"theorem", "lemma", "integral", "differential", "equation", "inequality",
	"combinatorics", "permutations", "probability", "expected value",
}

var symbolicTokens = []string{
	"\\frac", "\\sum", "\\int", "\\prod", "\\equiv", "\\pmod", "\\forall", "\\exists",
	"\\sqrt", "\\le", "\\ge", "\\neq", "\\in", "\\subset", "\\alpha", "\\beta", "\\theta",
	"```", "func ", "def ", "class ", "async ", "await ", "select ", "join ", "mutex",
	"=>", "<=", ">=", "!=", "==", "::", "&&", "||",
}

var trivialPrefixes = []string{
	"what is the capital of",
	"who is the",
	"when was ",
	"convert ",
	"translate ",
	"define ",
	"how many bits",
	"how many bytes",
	"hello",
	"hi ",
	"hey ",
	"return the json",
	"format this",
	"summarize ",
	"what color is",
}

// EstimateTokens provides a fast BPE-aligned token estimate without external tokenizers.
func EstimateTokens(text string) int {
	if text == "" {
		return 0
	}
	words := 0
	inWord := false
	punct := 0
	for _, r := range text {
		if unicode.IsSpace(r) {
			inWord = false
			continue
		}
		if unicode.IsPunct(r) || unicode.IsSymbol(r) {
			punct++
			inWord = false
			continue
		}
		if !inWord {
			words++
			inWord = true
		}
	}
	est := int(float64(words)*1.3) + (punct+1)/2
	charFloor := (len(text) + 3) / 4
	if charFloor > est {
		return charFloor
	}
	if est < 1 {
		return 1
	}
	return est
}

// ExtractFeatures scans the prompt once (plus fast substring checks on lowercased text)
// with zero regular expressions.
func ExtractFeatures(prompt string) Features {
	trimmed := strings.TrimSpace(prompt)
	lower := strings.ToLower(trimmed)

	var f Features
	f.CharCount = len(trimmed)
	f.EstimatedTokens = EstimateTokens(trimmed)

	if trimmed == "" {
		f.TrivialMatch = true
		f.TrivialPrior = 1.0
		return f
	}

	depth := 0
	inWord := false
	mathOps := 0
	digitRuns := 0
	prevDigit := false

	for _, r := range trimmed {
		if unicode.IsSpace(r) {
			inWord = false
			prevDigit = false
			continue
		}
		if !inWord {
			f.WordCount++
			inWord = true
		}
		if unicode.IsDigit(r) {
			if !prevDigit {
				digitRuns++
			}
			prevDigit = true
		} else {
			prevDigit = false
		}

		switch r {
		case '(', '[', '{':
			depth++
			if depth > f.MaxNestingDepth {
				f.MaxNestingDepth = depth
			}
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		case '.', '!', ';':
			f.SentenceCount++
		case '?':
			f.SentenceCount++
			f.QuestionCount++
		case '=', '+', '*', '/', '^', '%', '<', '>', '∑', '∫', '√', '≤', '≥', '≠', '∀', '∃', '$':
			mathOps++
		}
	}
	if f.SentenceCount == 0 {
		f.SentenceCount = 1
	}

	for _, phrase := range constraintPhrases {
		if strings.Contains(lower, phrase) {
			f.ConstraintHits++
		}
	}

	for _, tok := range symbolicTokens {
		if strings.Contains(lower, tok) {
			if tok == "```" || tok == "func " || tok == "def " || tok == "class " || tok == "async " || tok == "await " || tok == "select " || tok == "join " || tok == "mutex" {
				f.CodeHits++
			} else {
				f.SymbolicHits++
			}
		}
	}
	f.SymbolicHits += mathOps / 2
	if digitRuns >= 2 && mathOps >= 1 {
		f.SymbolicHits++
	}

	for _, pref := range trivialPrefixes {
		if strings.HasPrefix(lower, pref) && f.ConstraintHits == 0 && f.CodeHits == 0 && f.MaxNestingDepth <= 1 && mathOps <= 1 {
			f.TrivialMatch = true
			break
		}
	}
	if f.WordCount <= 9 && f.ConstraintHits == 0 && f.SymbolicHits == 0 && f.CodeHits == 0 && mathOps == 0 {
		f.TrivialMatch = true
	}

	// Normalize feature sub-scores into [0, 1] saturating curves.
	f.ConstraintScore = saturate(float64(f.ConstraintHits), 3.0)
	f.SymbolicScore = saturate(float64(f.SymbolicHits+f.CodeHits*2)+0.5*float64(f.MaxNestingDepth), 4.5)
	structRaw := float64(f.SentenceCount-1)*0.45 + float64(f.QuestionCount-1)*0.5 + float64(f.WordCount)/45.0
	if structRaw < 0 {
		structRaw = 0
	}
	f.StructuralScore = saturate(structRaw, 2.5)
	if f.TrivialMatch {
		f.TrivialPrior = 1.0
	}
	return f
}

func saturate(v, scale float64) float64 {
	if v <= 0 {
		return 0
	}
	return v / (v + scale)
}
