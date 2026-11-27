package rollout

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"
)

// EvalExpr evaluates a purely numeric arithmetic expression supporting +, -, *, /, %, ^,
// and nested parentheses. Returns (value, true) if valid, or (0, false) if non-numeric.
func EvalExpr(expr string) (float64, bool) {
	p := &exprParser{s: strings.TrimSpace(expr)}
	if p.s == "" {
		return 0, false
	}
	val, ok := p.parseAddSub()
	if !ok {
		return 0, false
	}
	p.skipSpaces()
	if p.pos != len(p.s) || math.IsNaN(val) || math.IsInf(val, 0) {
		return 0, false
	}
	return val, true
}

type exprParser struct {
	s   string
	pos int
}

func (p *exprParser) skipSpaces() {
	for p.pos < len(p.s) && unicode.IsSpace(rune(p.s[p.pos])) {
		p.pos++
	}
}

func (p *exprParser) parseAddSub() (float64, bool) {
	left, ok := p.parseMulDiv()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpaces()
		if p.pos >= len(p.s) {
			return left, true
		}
		op := p.s[p.pos]
		if op != '+' && op != '-' {
			return left, true
		}
		p.pos++
		right, ok := p.parseMulDiv()
		if !ok {
			return 0, false
		}
		if op == '+' {
			left += right
		} else {
			left -= right
		}
	}
}

func (p *exprParser) parseMulDiv() (float64, bool) {
	left, ok := p.parsePow()
	if !ok {
		return 0, false
	}
	for {
		p.skipSpaces()
		if p.pos >= len(p.s) {
			return left, true
		}
		op := p.s[p.pos]
		if op != '*' && op != '/' && op != '%' {
			return left, true
		}
		p.pos++
		right, ok := p.parsePow()
		if !ok {
			return 0, false
		}
		switch op {
		case '*':
			left *= right
		case '/':
			if math.Abs(right) < 1e-12 {
				return 0, false
			}
			left /= right
		case '%':
			ri := math.Round(right)
			li := math.Round(left)
			if math.Abs(right-ri) > 1e-9 || math.Abs(left-li) > 1e-9 || int64(ri) == 0 {
				return 0, false
			}
			res := int64(li) % int64(ri)
			if res < 0 {
				res += int64(math.Abs(ri))
			}
			left = float64(res)
		}
	}
}

func (p *exprParser) parsePow() (float64, bool) {
	base, ok := p.parseUnary()
	if !ok {
		return 0, false
	}
	p.skipSpaces()
	if p.pos < len(p.s) && p.s[p.pos] == '^' {
		p.pos++
		exp, ok := p.parsePow()
		if !ok {
			return 0, false
		}
		if math.Abs(exp) > 64 {
			// Guard against huge floats; modular arithmetic is not plain pow.
			return 0, false
		}
		return math.Pow(base, exp), true
	}
	return base, true
}

func (p *exprParser) parseUnary() (float64, bool) {
	p.skipSpaces()
	if p.pos >= len(p.s) {
		return 0, false
	}
	switch p.s[p.pos] {
	case '+':
		p.pos++
		return p.parseUnary()
	case '-':
		p.pos++
		v, ok := p.parseUnary()
		return -v, ok
	default:
		return p.parsePrimary()
	}
}

func (p *exprParser) parsePrimary() (float64, bool) {
	p.skipSpaces()
	if p.pos >= len(p.s) {
		return 0, false
	}
	if p.s[p.pos] == '(' {
		p.pos++
		v, ok := p.parseAddSub()
		if !ok {
			return 0, false
		}
		p.skipSpaces()
		if p.pos >= len(p.s) || p.s[p.pos] != ')' {
			return 0, false
		}
		p.pos++
		return v, true
	}

	start := p.pos
	hasDigit := false
	hasDot := false
	for p.pos < len(p.s) {
		ch := p.s[p.pos]
		if ch >= '0' && ch <= '9' {
			hasDigit = true
			p.pos++
			continue
		}
		if ch == '.' && !hasDot {
			hasDot = true
			p.pos++
			continue
		}
		if ch == ',' {
			// Allow thousands separator inside numbers like 2,401 if followed by digits.
			p.pos++
			continue
		}
		break
	}
	if !hasDigit {
		return 0, false
	}
	numStr := strings.ReplaceAll(p.s[start:p.pos], ",", "")
	val, err := strconv.ParseFloat(numStr, 64)
	if err != nil {
		return 0, false
	}
	return val, true
}

// EquationCheck summarizes numeric equality verification across a reasoning step.
type EquationCheck struct {
	Checked int
	Passed  int
	Failed  int
	Details string
}

// VerifyStepEquations scans a step for inline numeric equations (e.g., "17 * 8 = 136" or
// "3 * 4 + 2 = 14") and verifies arithmetic equality. Equations containing letters/variables
// or modular congruence syntax are skipped safely without false negatives.
func VerifyStepEquations(step string) EquationCheck {
	var res EquationCheck
	lines := strings.Split(step, "\n")
	for _, line := range lines {
		// Split clauses by common punctuation to isolate candidate equations.
		clauses := splitClauses(line)
		for _, clause := range clauses {
			if !strings.Contains(clause, "=") {
				continue
			}
			// Skip inequalities or comparisons or modular statements.
			if strings.Contains(clause, "!=") || strings.Contains(clause, "<=") || strings.Contains(clause, ">=") || strings.Contains(clause, "==") || strings.Contains(strings.ToLower(clause), "mod") {
				continue
			}
			parts := strings.Split(clause, "=")
			if len(parts) < 2 {
				continue
			}
			for i := 0; i < len(parts)-1; i++ {
				lhsRaw := cleanExprFragment(parts[i], true)
				rhsRaw := cleanExprFragment(parts[i+1], false)
				if lhsRaw == "" || rhsRaw == "" {
					continue
				}
				if !hasOperator(lhsRaw) && !hasOperator(rhsRaw) {
					continue
				}
				lv, lok := EvalExpr(lhsRaw)
				rv, rok := EvalExpr(rhsRaw)
				if !lok || !rok {
					continue
				}
				res.Checked++
				tol := 1e-4 * math.Max(1.0, math.Max(math.Abs(lv), math.Abs(rv)))
				if math.Abs(lv-rv) <= tol {
					res.Passed++
				} else {
					res.Failed++
					if res.Details == "" {
						res.Details = fmt.Sprintf("arithmetic mismatch: %s (%.4g) != %s (%.4g)", lhsRaw, lv, rhsRaw, rv)
					}
				}
			}
		}
	}
	return res
}

func splitClauses(s string) []string {
	return strings.FieldsFunc(s, func(r rune) bool {
		return r == ';' || r == ',' || r == '\n'
	})
}

func hasOperator(expr string) bool {
	return strings.ContainsAny(expr, "+-*/%^")
}

func cleanExprFragment(raw string, takeTail bool) string {
	s := strings.TrimSpace(raw)
	s = strings.Trim(s, ".:$`\"'")
	if s == "" {
		return ""
	}
	// Trim trailing period/words on RHS or leading prose on LHS so "Compute 17 * 8 = 126 units"
	// extracts "17 * 8" and "126". Keep arithmetic '*' intact.
	tokens := strings.Fields(s)
	if len(tokens) == 0 {
		return ""
	}
	isMathTok := func(tok string) bool {
		tok = strings.Trim(tok, ".,:;?!$`")
		if tok == "" {
			return false
		}
		for _, r := range tok {
			if (r >= '0' && r <= '9') || strings.ContainsRune("+-*/%^().", r) {
				continue
			}
			return false
		}
		return true
	}

	if takeTail {
		idx := len(tokens)
		for idx > 0 && isMathTok(tokens[idx-1]) {
			idx--
		}
		if idx == len(tokens) {
			return ""
		}
		return strings.Trim(strings.Join(tokens[idx:], " "), ".,:;?!$`")
	}

	idx := 0
	for idx < len(tokens) && isMathTok(tokens[idx]) {
		idx++
	}
	if idx == 0 {
		return ""
	}
	return strings.Trim(strings.Join(tokens[:idx], " "), ".,:;?!$`")
}
