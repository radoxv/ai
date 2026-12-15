// Deadline-enforced inference execution helpers built over base.context.with_timeout.
// Synchronous blocking providers cannot be forcibly preempted mid-call; deadlines are
// enforced before provider entry, cooperatively inside pure-V scans/loops, and again
// immediately after output validation before returning or copying into dst.
module inference

import ai
import base.context as bctx
import base.errors
import base.resources
import tensor
import time

const max_timeout_ms = u64(max_i64) / u64(1_000_000)

fn checked_timeout_duration(timeout_ms u64) !time.Duration {
	if timeout_ms == 0 || timeout_ms > max_timeout_ms {
		return errors.new_literal(err_invalid_config, .invalid_input, 'timeout_ms is zero or overflows duration')
	}
	return time.Duration(i64(timeout_ms) * i64(1_000_000))
}

fn derive_timed_ctx(mut parent bctx.Context, timeout_ms u64, ctx_opts bctx.ContextOptions) !(bctx.Context, bctx.Cancel) {
	if !parent.is_initialized() {
		return errors.new_literal(err_invalid_context, .invalid_input, 'parent context is not initialized')
	}
	ctx_opts.validate() or {
		errors.destroy_error(err)
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid context options')
	}
	dur := checked_timeout_duration(timeout_ms)!
	ai.check_ctx(&parent, err_invalid_context, err_canceled, err_deadline_exceeded)!
	return bctx.with_timeout(mut parent, dur, ctx_opts) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == bctx.err_invalid_options || code == bctx.err_invalid_timeout {
			return errors.new_literal(err_invalid_config, .invalid_input, 'invalid timeout or context options')
		}
		if code == bctx.err_limit_exceeded {
			return errors.new_literal(err_budget_exceeded, .limit_exceeded, 'parent context child slot limit exceeded')
		}
		if code == bctx.err_closed {
			return errors.new_literal(err_closed, .closed, 'parent context is closed')
		}
		if code == bctx.err_canceled {
			return errors.new_literal(err_canceled, .canceled, 'parent context canceled')
		}
		if code == bctx.err_deadline_exceeded {
			return errors.new_literal(err_deadline_exceeded, .timeout, 'parent context deadline exceeded')
		}
		return errors.new_literal(err_invalid_context, .invalid_input, 'failed to derive timed context')
	}
}

// run_timed derives a child timeout context clamped to parent's deadline using
// s.opts.timeout_ms and executes run_owned, transferring the output budget Lease
// to TensorOutput until TensorOutput.destroy(). Releases child context state
// before returning on both success and failure paths.
pub fn (s &Session) run_timed(mut parent bctx.Context, inputs []TensorInput, mut budget resources.Budget, ctx_opts bctx.ContextOptions) !TensorOutput {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'session is not initialized')
	}
	if s.closed {
		return errors.new_literal(err_closed, .closed, 'session is closed')
	}
	child, mut cancel := derive_timed_ctx(mut parent, s.opts.timeout_ms, ctx_opts)!
	// Box child Context in a 1-slot slice so taking &c_box[0] avoids V 0.5.3 stack memdup.
	mut c_box := []bctx.Context{cap: 1}
	unsafe { c_box.flags.set(.noslices) }
	c_box << child
	c_ref := unsafe { &c_box[0] }
	if out := s.run_owned(c_ref, inputs, mut budget) {
		cancel.close()
		c_box[0].destroy()
		unsafe { c_box.free() }
		return out
	} else {
		cancel.close()
		c_box[0].destroy()
		unsafe { c_box.free() }
		return err
	}
}

// run_into_timed derives a child timeout context clamped to parent's deadline using
// s.opts.timeout_ms and executes run_into without mutating dst on timeout or error.
pub fn (s &Session) run_into_timed(mut parent bctx.Context, inputs []TensorInput, mut dst tensor.TensorMutView[f64], mut budget resources.Budget, ctx_opts bctx.ContextOptions) !u64 {
	if !s.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'session is not initialized')
	}
	if s.closed {
		return errors.new_literal(err_closed, .closed, 'session is closed')
	}
	child, mut cancel := derive_timed_ctx(mut parent, s.opts.timeout_ms, ctx_opts)!
	mut c_box := []bctx.Context{cap: 1}
	unsafe { c_box.flags.set(.noslices) }
	c_box << child
	defer {
		cancel.close()
		c_box[0].destroy()
		unsafe { c_box.free() }
	}
	c_ref := unsafe { &c_box[0] }
	return s.run_into(c_ref, inputs, mut dst, mut budget)
}
