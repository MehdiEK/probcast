
---
applyTo: "tests/**/*.py"
---

# Testing Instructions

## 1. General Principles

- Use pytest.
- Follow the existing test directory structure.
- Follow existing naming conventions and test organization.
- Write deterministic and reproducible tests.
- Keep tests independent of one another.
- Test public behavior rather than private implementation details.
- Avoid duplicating tests already covered by shared utilities.

## 2. Test Organization

Organize tests by module and functionality.

Use separate classes or clearly separated sections for different functions when consistent with the existing project.

Use descriptive test names that explain the expected behavior.

Use pytest.mark.parametrize when it reduces duplication and improves readability.

Avoid excessive parametrization when individual cases deserve separate explanations.

## 3. Types of Tests

Where relevant, cover:

### Known-value tests
- Use hand-computed expected values.
- Include brief arithmetic comments for non-obvious calculations.
- Test representative normal cases.

### Consistency and mathematical properties
- Test mathematical invariants.
- Test boundary conditions.
- Test expected relationships between related functions.
- Test transformations and invariance properties where applicable.

### Input compatibility
- Test supported input types.
- Test expected behavior for different numerical types.
- Test dimensionality and shape requirements.
- Test array-like behavior.

### Edge cases
- Empty inputs.
- Single-element inputs.
- Boundary values.
- Degenerate cases.
- Very large or small values.
- Numerical precision issues.

### Error handling
- Test invalid inputs.
- Check the expected exception type.
- Check the error message when it is part of the established API.
- Verify that errors from shared validators propagate correctly.

## 4. Test Quality

- Avoid testing implementation details unnecessarily.
- Avoid excessive mocking.
- Prefer simple, explicit test data.
- Use pytest.approx for floating-point comparisons when appropriate.
- Do not use overly broad assertions.
- Make failures easy to understand.

## 5. Shared Validation

When a function relies on an existing validator:

- Test that the function correctly delegates validation.
- Test representative invalid inputs through the public function.
- Do not duplicate the validator's complete test suite.
- Do not modify validator tests unless explicitly requested.

## 6. Test Dependencies

Use existing project dependencies and fixtures.

Do not introduce new test dependencies without justification.