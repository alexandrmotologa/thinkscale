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

// ModPow computes (base^exp) mod m safely for arbitrary non-negative exponents without overflow.
func ModPow(base, exp, m int64) (int64, bool) {
	if m <= 0 || exp < 0 {
		return 0, false
	}
	res := int64(1) % m
	b := ((base % m) + m) % m
	e := exp
	for e > 0 {
		if e&1 == 1 {
			res = mulMod(res, b, m)
		}
		b = mulMod(b, b, m)
		e >>= 1
	}
	return res, true
}

func mulMod(a, b, m int64) int64 {
	// Guard against 64-bit overflow via Russian peasant multiplication when operands are large.
	if a == 0 || b == 0 {
		return 0
	}
	if a <= math.MaxInt64/b {
		return (a * b) % m
	}
	var res int64
	a %= m
	for b > 0 {
		if b&1 == 1 {
			res = (res + a) % m
		}
		a = (a * 2) % m
		b >>= 1
	}
	return res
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

// EquationCheck summarizes numeric, modular, and substituted symbolic verification across a step.
type EquationCheck struct {
	Checked int
	Passed  int
	Failed  int
	Details string
}

// CollectAssignments builds a map of scalar variable bindings (e.g., "x = 10", "a = 9")
// from prior reasoning steps so subsequent steps can verify symbolic substitution.
func CollectAssignments(steps []StepNode) map[string]float64 {
	vars := make(map[string]float64)
	for _, st := range steps {
		ExtractStepAssignments(st.Content, vars)
	}
	return vars
}

// ExtractStepAssignments extracts simple scalar assignments like "x = 10" or "a = 9" from text.
func ExtractStepAssignments(text string, vars map[string]float64) {
	if vars == nil {
		return
	}
	for _, clause := range splitClauses(text) {
		if !strings.Contains(clause, "=") || strings.Contains(clause, "!=") || strings.Contains(clause, "<=") || strings.Contains(clause, ">=") || strings.Contains(clause, "==") {
			continue
		}
		parts := strings.Split(clause, "=")
		if len(parts) != 2 {
			continue
		}
		lhsFields := strings.Fields(strings.TrimSpace(parts[0]))
		if len(lhsFields) == 0 {
			continue
		}
		// Reject expressions like "a - b = 7" where the variable is preceded by an operator.
		if len(lhsFields) >= 2 {
			prev := lhsFields[len(lhsFields)-2]
			if strings.ContainsAny(prev, "+-*/%^") {
				continue
			}
		}
		name := strings.Trim(lhsFields[len(lhsFields)-1], ".:$`\"'()")
		if !isSimpleVarName(name) {
			continue
		}
		rhs := cleanExprFragment(parts[1], false)
		if rhs == "" {
			continue
		}
		if val, ok := EvalExpr(rhs); ok {
			vars[name] = val
		}
	}
}

func isSimpleVarName(s string) bool {
	if len(s) == 0 || len(s) > 12 {
		return false
	}
	for i, r := range s {
		if unicode.IsLetter(r) || r == '_' {
			continue
		}
		if i > 0 && unicode.IsDigit(r) {
			continue
		}
		return false
	}
	// Avoid common prose words misread as variables.
	switch strings.ToLower(s) {
	case "is", "are", "was", "be", "the", "and", "or", "for", "mod", "step", "answer", "result":
		return false
	}
	return true
}

// VerifyStepEquations scans a step for inline numeric equations without prior bindings.
func VerifyStepEquations(step string) EquationCheck {
	return VerifyStepEquationsWithVars(step, nil)
}

// VerifyStepEquationsWithVars verifies numeric equations, modular congruences
// (e.g., "7^2026 mod 100 = 49" or "2401 ≡ 1 (mod 100)"), and symbolic equations
// whose variables were bound in earlier steps (e.g., "x = 10" -> "3*x + 14 = 44").
func VerifyStepEquationsWithVars(step string, priorVars map[string]float64) EquationCheck {
	var res EquationCheck
	vars := make(map[string]float64, len(priorVars)+4)
	for k, v := range priorVars {
		vars[k] = v
	}

	lines := strings.Split(step, "\n")
	for _, line := range lines {
		clauses := splitClauses(line)
		for _, clause := range clauses {
			// 1. Check modular congruences: "A ≡ B (mod M)" or "A = B (mod M)"
			if checkModularClause(clause, vars, &res) {
				continue
			}

			if !strings.Contains(clause, "=") {
				continue
			}
			if strings.Contains(clause, "!=") || strings.Contains(clause, "<=") || strings.Contains(clause, ">=") || strings.Contains(clause, "==") {
				continue
			}
			// Extract inline assignment in this clause for later clauses in same step.
			ExtractStepAssignments(clause, vars)

			parts := strings.Split(clause, "=")
			if len(parts) < 2 {
				continue
			}
			for i := 0; i < len(parts)-1; i++ {
				lhsRaw := cleanExprWithVars(parts[i], true, vars)
				rhsRaw := cleanExprWithVars(parts[i+1], false, vars)
				if lhsRaw == "" || rhsRaw == "" {
					continue
				}
				if !hasOperator(lhsRaw) && !hasOperator(rhsRaw) {
					continue
				}
				lv, lok := evalWithVars(lhsRaw, vars)
				rv, rok := evalWithVars(rhsRaw, vars)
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

// checkModularClause checks statements like:
// - "7^2026 mod 100 = 49"
// - "2401 ≡ 1 (mod 100)"
// - "7^4 ≡ 1 (mod 100)"
func checkModularClause(clause string, vars map[string]float64, res *EquationCheck) bool {
	lower := strings.ToLower(clause)
	if !strings.Contains(lower, "mod") && !strings.Contains(clause, "≡") {
		return false
	}

	// Pattern A: "... (mod M)" with "=" or "≡"
	if modIdx := strings.Index(lower, "(mod "); modIdx >= 0 {
		endParen := strings.IndexByte(lower[modIdx:], ')')
		if endParen > 5 {
			modExpr := strings.TrimSpace(clause[modIdx+5 : modIdx+endParen])
			mv, mok := evalIntExpr(modExpr, vars)
			if mok && mv > 0 {
				body := strings.TrimSpace(clause[:modIdx])
				sep := "≡"
				if !strings.Contains(body, sep) {
					sep = "="
				}
				parts := strings.Split(body, sep)
				if len(parts) == 2 {
					lhs := cleanExprWithVars(parts[0], true, vars)
					rhs := cleanExprWithVars(parts[1], false, vars)
					lv, lok := evalIntMod(lhs, mv, vars)
					rv, rok := evalIntMod(rhs, mv, vars)
					if lok && rok {
						res.Checked++
						if lv == rv {
							res.Passed++
						} else {
							res.Failed++
							if res.Details == "" {
								res.Details = fmt.Sprintf("modular mismatch: %s (%d) != %s (%d) mod %d", lhs, lv, rhs, rv, mv)
							}
						}
						return true
					}
				}
			}
		}
	}

	// Pattern B: "A mod M = R"
	if eqIdx := strings.IndexByte(clause, '='); eqIdx > 0 {
		lhsFull := strings.TrimSpace(clause[:eqIdx])
		rhsFull := cleanExprWithVars(clause[eqIdx+1:], false, vars)
		lhsLower := strings.ToLower(lhsFull)
		if mPos := strings.LastIndex(lhsLower, " mod "); mPos > 0 {
			aPart := cleanExprWithVars(lhsFull[:mPos], true, vars)
			mPart := cleanExprWithVars(lhsFull[mPos+5:], false, vars)
			mv, mok := evalIntExpr(mPart, vars)
			if mok && mv > 0 {
				lv, lok := evalIntMod(aPart, mv, vars)
				rv, rok := evalIntMod(rhsFull, mv, vars)
				if lok && rok {
					res.Checked++
					if lv == rv {
						res.Passed++
					} else {
						res.Failed++
						if res.Details == "" {
							res.Details = fmt.Sprintf("modular mismatch: %s mod %d (%d) != %s (%d)", aPart, mv, lv, rhsFull, rv)
						}
					}
					return true
				}
			}
		}
	}
	return true
}

func evalIntExpr(expr string, vars map[string]float64) (int64, bool) {
	v, ok := evalWithVars(expr, vars)
	if !ok {
		return 0, false
	}
	r := math.Round(v)
	if math.Abs(v-r) > 1e-9 {
		return 0, false
	}
	return int64(r), true
}

func evalIntMod(expr string, m int64, vars map[string]float64) (int64, bool) {
	s := strings.TrimSpace(expr)
	if s == "" || m <= 0 {
		return 0, false
	}
	// Support large powers "base^exp" directly under ModPow
	if caret := strings.IndexByte(s, '^'); caret > 0 && !strings.ContainsAny(s[:caret], "+*/%") && !strings.ContainsAny(s[caret+1:], "+*/%") {
		bStr := strings.Trim(s[:caret], "() ")
		eStr := strings.Trim(s[caret+1:], "() ")
		bv, bok := evalIntExpr(bStr, vars)
		ev, eok := evalIntExpr(eStr, vars)
		if bok && eok && ev >= 0 {
			return ModPow(bv, ev, m)
		}
	}
	v, ok := evalIntExpr(s, vars)
	if !ok {
		return 0, false
	}
	r := ((v % m) + m) % m
	return r, true
}

func evalWithVars(expr string, vars map[string]float64) (float64, bool) {
	if v, ok := EvalExpr(expr); ok {
		return v, true
	}
	if len(vars) == 0 {
		return 0, false
	}
	sub := substituteVariables(expr, vars)
	return EvalExpr(sub)
}

func substituteVariables(expr string, vars map[string]float64) string {
	// Insert explicit '*' in implicit multiplication like "3x" or "2(x)"
	var norm strings.Builder
	runes := []rune(expr)
	for i, r := range runes {
		if i > 0 {
			prev := runes[i-1]
			if (unicode.IsDigit(prev) || prev == ')') && (unicode.IsLetter(r) || r == '(') {
				norm.WriteByte('*')
			}
		}
		norm.WriteRune(r)
	}
	s := norm.String()

	var out strings.Builder
	for i := 0; i < len(s); {
		if unicode.IsLetter(rune(s[i])) || s[i] == '_' {
			j := i + 1
			for j < len(s) && (unicode.IsLetter(rune(s[j])) || unicode.IsDigit(rune(s[j])) || s[j] == '_') {
				j++
			}
			ident := s[i:j]
			if val, ok := vars[ident]; ok {
				out.WriteByte('(')
				out.WriteString(strconv.FormatFloat(val, 'g', 12, 64))
				out.WriteByte(')')
			} else {
				out.WriteString(ident)
			}
			i = j
			continue
		}
		out.WriteByte(s[i])
		i++
	}
	return out.String()
}

func cleanExprWithVars(raw string, takeTail bool, vars map[string]float64) string {
	if len(vars) == 0 {
		return cleanExprFragment(raw, takeTail)
	}
	s := strings.TrimSpace(raw)
	s = strings.Trim(s, ".:$`\"'")
	if s == "" {
		return ""
	}
	tokens := strings.Fields(s)
	if len(tokens) == 0 {
		return ""
	}
	isToken := func(tok string) bool {
		tok = strings.Trim(tok, ".,:;?!$`")
		if tok == "" {
			return false
		}
		// Allow math ops, digits, or bound variable identifiers (including "3x", "x^2").
		sub := substituteVariables(tok, vars)
		for _, r := range sub {
			if (r >= '0' && r <= '9') || strings.ContainsRune("+-*/%^().", r) {
				continue
			}
			return false
		}
		return true
	}

	if takeTail {
		idx := len(tokens)
		for idx > 0 && isToken(tokens[idx-1]) {
			idx--
		}
		if idx == len(tokens) {
			return ""
		}
		return strings.Trim(strings.Join(tokens[idx:], " "), ".,:;?!$`")
	}
	idx := 0
	for idx < len(tokens) && isToken(tokens[idx]) {
		idx++
	}
	if idx == 0 {
		return ""
	}
	return strings.Trim(strings.Join(tokens[:idx], " "), ".,:;?!$`")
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
