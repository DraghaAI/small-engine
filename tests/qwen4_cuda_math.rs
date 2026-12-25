//! Phase 3 vendor-free CUDA numeric tests. No Cargo module changes are needed.
//! Run on Blackwell with: DRAGHAENGINE_CUDA_SHIM_DIR=build/release/cuda_shims \
//! cargo test --release --features cuda --test qwen4_cuda_math -- --test-threads=1

#[cfg(feature = "cuda")]
mod cuda {
    use dragha_engine::device::cuda::ffi::cached_library;
    use dragha_engine::device::cuda::CudaBuffer;
    use std::os::raw::{c_char, c_void};

    type Stream = *mut c_void;
    #[allow(dead_code)]
    type F32Fn = unsafe extern "C" fn(*mut f32, Stream) -> i32;
    type LastError = unsafe extern "C" fn() -> *const c_char;
    type Null = *mut c_void;
    const NULL: Null = std::ptr::null_mut();

    fn enabled() -> bool {
        std::env::var_os("DRAGHAENGINE_CUDA_SHIM_DIR").is_some()
            && dragha_engine::device::cuda::ffi::cuda_available()
    }
    fn c_prefix(name: &str) -> String {
        name.strip_prefix("dragha_engine_")
            .map(|rest| format!("qwen_{rest}"))
            .unwrap_or_else(|| name.to_string())
    }
    fn init(name: &str) {
        let f=sym::<unsafe extern "C" fn(i32)->i32>(name,&format!("{}_init", c_prefix(name)));
        let status=unsafe{f(0)};
        if status!=0{err(name,status);}
    }
    // Keep symbols explicit to make missing library exports immediately evident.
    fn sym<T: Copy>(name: &str, symbol: &str) -> T {
        unsafe { cached_library(name, &[format!("lib{name}.so").as_str()]).expect("library").symbol(symbol).expect("symbol") }
    }
    fn ptr<T>(b: &CudaBuffer) -> *const T { b.ptr as usize as *const T }
    fn mptr<T>(b: &CudaBuffer) -> *mut T { b.ptr as usize as *mut T }
    fn upload<T: Copy>(v: &[T]) -> CudaBuffer {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) };
        CudaBuffer::from_host_bytes(bytes).expect("H2D")
    }
    fn download<T: Copy>(n: usize, b: &CudaBuffer) -> Vec<T> {
        let bytes = b.to_host_bytes().expect("D2H");
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), n) }.to_vec()
    }
    fn bf(x: f32) -> u16 { let u=x.to_bits(); ((u+0x7fff+((u>>16)&1))>>16) as u16 }
    fn fb(x: u16) -> f32 { f32::from_bits((x as u32)<<16) }
    fn fp8(x: u8) -> f32 {
        if x&0x7f == 0x7f { return f32::NAN; }
        let e=((x>>3)&15) as i32; let m=(x&7) as i32;
        let v=if e==0 { (m as f32)*512f32.powi(-1) } else { (8+m) as f32*2f32.powi(e-10) };
        if x&0x80 != 0 {-v} else {v}
    }
    fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
    fn silu(x: f32) -> f32 { x * sigmoid(x) }
    fn maxerr(a:&[f32],b:&[f32],tol:f32) {for(i,(x,y))in a.iter().zip(b).enumerate(){assert!((x-y).abs()<=tol,"idx {i}: {x} vs {y}, max tol {tol}");}}
    fn err(lib:&str,status:i32) {if status!=0{let f=sym::<LastError>(lib,&format!("{}_last_error", c_prefix(lib)));let p=unsafe{f()};panic!("{lib}: status {status}: {}",if p.is_null(){"null".into()}else{unsafe{std::ffi::CStr::from_ptr(p).to_string_lossy()}})}}
    fn sorted_top(logits: &[f32], k: usize) -> (Vec<i32>,Vec<f32>) {
        let mx=logits.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        let probs:Vec<f32>=logits.iter().map(|x|(x-mx).exp()).collect();
        let sum: f32=probs.iter().sum();
        let mut remaining:Vec<usize>=(0..logits.len()).collect();
        remaining.sort_by(|a,b| probs[*b].total_cmp(&probs[*a]));
        remaining.truncate(k);
        let selected: f32=remaining.iter().map(|i|probs[*i]/sum).sum();
        (remaining.iter().map(|i|*i as i32).collect(),remaining.iter().map(|i|probs[*i]/sum/selected).collect())
    }

    #[test]
    fn fp8_block_matvec_selected_experts_and_router() {
        if !enabled(){return;}
        let lib="dragha_engine_gemm_moe";init(lib);
        type Gate=unsafe extern "C" fn(*const f32,*mut i32,*mut f32,i32,i32,i32,Stream)->i32;
        type Fp8=unsafe extern "C" fn(*const u16,*const u8,*const f32,*mut f32,i32,i32,i32,Stream)->i32;
        type Selected=unsafe extern "C" fn(*const u16,*const u8,*const f32,i32,*const i32,*const f32,*mut f32,i32,i32,i32,i32,i64,i64,Stream)->i32;
        let (tokens,experts,top)=(2,7,3);
        let logits:Vec<f32>=(0..tokens*experts).map(|i|(((i*5)%13)as isize-6)as f32*0.5).collect();
        let lg=upload(&logits);let outi=upload::<i32>(&vec![0;tokens*top]);let outw=upload::<f32>(&vec![0.;tokens*top]);
        err(lib,unsafe{sym::<Gate>(lib,"qwen_moe_gate_topk")(ptr(&lg),mptr(&outi),mptr(&outw),tokens as i32,experts as i32,top as i32,NULL)});
        let _i:Vec<i32>=download(tokens*top,&outi);let _w:Vec<f32>=download(tokens*top,&outw);
        for t in 0..tokens{let(ei,ew)=sorted_top(&logits[t*experts..(t+1)*experts],top);assert_eq!(_i[t*top..(t+1)*top],ei);maxerr(&_w[t*top..(t+1)*top],&ew,2e-5);}
        let(k,n)=(150,130); // deliberately partial blocks in both dimensions
        let x:Vec<u16>=(0..tokens*k).map(|i|bf((((i*3)%19)as isize-9)as f32*0.125)).collect();
        let w:Vec<u8>=(0..experts*n*k).map(|i|((i*19+3)%127+128*((i%7==0)as usize))as u8).collect();
        let s:Vec<f32>=(0..experts*2*2).map(|i|0.5+(i%3)as f32*0.25).collect();
        let xd=upload(&x);let wd=upload(&w);let sd=upload(&s);let yd=upload::<f32>(&vec![0.;tokens*n]);
        err(lib,unsafe{sym::<Selected>(lib,"qwen_moe_fp8_selected_matvec")(ptr(&xd),ptr(&wd),ptr(&sd),experts as i32,ptr(&outi),ptr(&outw),mptr(&yd),tokens as i32,n as i32,k as i32,top as i32,(n*k)as i64,4,NULL)});
        let actual:Vec<f32>=download(tokens*n,&yd);
        for t in 0..tokens{for col in 0..n{let mut expected=0.;for j in 0..top{let expert=_i[t*top+j]as usize;for base in(0..k).step_by(128){let mut sum=0.;for idx in base..(base+128).min(k){sum+=fb(x[t*k+idx])*fp8(w[(expert*n+col)*k+idx]);}expected+=sum*s[expert*4+(col/128)*2+base/128]*_w[t*top+j];}}assert!((actual[t*n+col]-expected).abs()<2e-4);}}
        let status=unsafe{sym::<Fp8>(lib,"qwen_moe_fp8_expert_matvec")(NULL.cast(),ptr(&wd),ptr(&sd),mptr(&yd),1,n as i32,k as i32,NULL)};
        assert_eq!(status,-1);
    }

    #[test]
    fn dense_fp8_block128_crosses_tile_boundaries() {
        if !enabled() {
            return;
        }
        let gemm = "dragha_engine_gemm_moe";
        let ops = "dragha_engine_ops";
        let drafter = "dragha_engine_dflash2";
        init(gemm);
        init(ops);
        init(drafter);
        type Gemm = unsafe extern "C" fn(
            *const u16, *const u8, *const f32, *mut f32, i32, i32, i32, i32, Stream,
        ) -> i32;
        type Argmax = unsafe extern "C" fn(
            *const u16, *const u8, *const f32, *mut i32, i32, i32, i32, Null, usize, Stream,
        ) -> i32;
        type TopK = unsafe extern "C" fn(
            *const u16, *const u8, *const f32, *mut i32, *mut f32, i32, i32, i32,
            Null, usize, Stream,
        ) -> i32;
        let run_gemm = sym::<Gemm>(gemm, "qwen_gemm_fp8_block128_nt");
        let run_argmax = sym::<Argmax>(ops, "qwen_lm_head_fp8_block128_argmax");
        let run_topk = sym::<TopK>(drafter, "qwen_dflash2_lm_head_fp8_block128_topk16");
        let n = 131;
        // Vector widths and ragged tails, crossing K and N scale-block boundaries.
        for k in [129, 256, 257] {
            let k_blocks = (k + 127) / 128;
            let scales: Vec<f32> = (0..2 * k_blocks).map(|i| (i + 1) as f32 * 0.125).collect();
            let codes = [0x00, 0x30, 0x38, 0xb0, 0xb8];
            let weights: Vec<u8> = (0..n * k)
                .map(|i| codes[(i / k + i % k) % codes.len()])
                .collect();
            let wd = upload(&weights);
            let sd = upload(&scales);
            for m in [1, 3, 33] {
                // These activations are powers of two, exactly representable in the TC path.
                let input: Vec<u16> = (0..m * k)
                    .map(|i| bf([1.0, -0.5, 0.25, 0.0][(i + i / k) % 4]))
                    .collect();
                let mut reference = Vec::with_capacity(m * n);
                for row in input.chunks_exact(k) {
                    for (col, weight) in weights.chunks_exact(k).enumerate() {
                        let dot: f32 = row
                            .iter()
                            .zip(weight)
                            .enumerate()
                            .map(|(j, (&x, &w))| {
                                fb(x) * fp8(w) * scales[(col / 128) * k_blocks + j / 128]
                            })
                            .sum();
                        reference.push(dot);
                    }
                }
                let xd = upload(&input);
                let yd = upload(&vec![0f32; m * n]);
                err(gemm, unsafe {
                    run_gemm(ptr(&xd), ptr(&wd), ptr(&sd), mptr(&yd), m as i32, n as i32, k as i32, 1, NULL)
                });
                maxerr(&download::<f32>(m * n, &yd), &reference, 1e-4);
                // BF16 output mode (out_is_fp32=0): same reference, BF16
                // rounding only (half-ulp is ~0.2% relative; allow 1%).
                let yd_bf16 = upload::<u16>(&vec![0u16; m * n]);
                err(gemm, unsafe {
                    run_gemm(ptr(&xd), ptr(&wd), ptr(&sd), mptr::<u16>(&yd_bf16).cast::<f32>(), m as i32, n as i32, k as i32, 0, NULL)
                });
                for (got, expected) in download::<u16>(m * n, &yd_bf16).iter().zip(&reference) {
                    let expected = *expected;
                    let tol = 1e-3 + 0.01 * expected.abs();
                    assert!((fb(*got) - expected).abs() <= tol, "bf16 k={k} m={m}: {} vs {expected}", fb(*got));
                }
                let ids = upload(&vec![-1i32; m]);
                let topk_ids = upload(&vec![-1i32; m * 16]);
                let topk_values = upload(&vec![0f32; m * 16]);
                err(ops, unsafe {
                    run_argmax(
                        ptr(&xd), ptr(&wd), ptr(&sd), mptr(&ids), m as i32, n as i32, k as i32,
                        NULL, 0, NULL,
                    )
                });
                err(drafter, unsafe {
                    run_topk(
                        ptr(&xd), ptr(&wd), ptr(&sd), mptr(&topk_ids), mptr(&topk_values),
                        m as i32, n as i32, k as i32, NULL, 0, NULL,
                    )
                });
                let ids = download::<i32>(m, &ids);
                let topk_ids = download::<i32>(m * 16, &topk_ids);
                let topk_values = download::<f32>(m * 16, &topk_values);
                for (row, scores) in reference.chunks_exact(n).enumerate() {
                    let mut descending: Vec<usize> = (0..n).collect();
                    descending.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
                    assert_eq!(ids[row], descending[0] as i32);
                    for (rank, &token) in descending.iter().take(16).enumerate() {
                        assert_eq!(topk_ids[row * 16 + rank], token as i32);
                        assert!((topk_values[row * 16 + rank] - scores[token]).abs() < 1e-4);
                    }
                }
            }
        }
    }

    #[test]
    fn dense_fp8_rowwise_ragged_tail_matches_reference() {
        if !enabled() {
            return;
        }
        let gemm = "dragha_engine_gemm_moe";
        type Gemm = unsafe extern "C" fn(
            *const u16, *const u8, *const f32, *mut f32, i32, i32, i32, i32, Stream,
        ) -> i32;
        // Probe the rowwise export before init() (sym()/init() panic on a
        // missing symbol): a stale shim without it no-ops like !enabled()
        // above, instead of failing this test. Block128 symbols stay strict.
        let lib_handle = match cached_library(gemm, &["libdragha_engine_gemm_moe.so"]) {
            Ok(lib) => lib,
            Err(_) => return,
        };
        let symbol_result = unsafe { lib_handle.symbol("qwen_gemm_fp8_rowwise_nt") };
        let run_gemm: Gemm = match symbol_result {
            Ok(f) => f,
            Err(_) => return,
        };
        init(gemm);
        let n = 131;
        // m < 32 and ragged k keep this on the fused decode kernels (the
        // cuBLASLt rowwise path requires m >= 32 and k % 16 == 0), so the
        // scalar tail with its per-chunk scale is exercised at k = 257.
        for k in [256, 257] {
            let row_scales: Vec<f32> =
                (0..n).map(|col| 0.125 * ((col % 7) + 1) as f32).collect();
            let codes = [0x00, 0x30, 0x38, 0xb0, 0xb8];
            let weights: Vec<u8> = (0..n * k)
                .map(|i| codes[(i / k + i % k) % codes.len()])
                .collect();
            let wd = upload(&weights);
            let sd = upload(&row_scales);
            for m in [1, 3] {
                // Powers of two, exactly representable in the decode path.
                let input: Vec<u16> = (0..m * k)
                    .map(|i| bf([1.0, -0.5, 0.25, 0.0][(i + i / k) % 4]))
                    .collect();
                let mut reference = Vec::with_capacity(m * n);
                for row in input.chunks_exact(k) {
                    for (col, weight) in weights.chunks_exact(k).enumerate() {
                        let dot: f32 = row
                            .iter()
                            .zip(weight)
                            .map(|(&x, &w)| fb(x) * fp8(w) * row_scales[col])
                            .sum();
                        reference.push(dot);
                    }
                }
                let xd = upload(&input);
                let yd = upload(&vec![0f32; m * n]);
                err(gemm, unsafe {
                    run_gemm(ptr(&xd), ptr(&wd), ptr(&sd), mptr(&yd), m as i32, n as i32, k as i32, 1, NULL)
                });
                maxerr(&download::<f32>(m * n, &yd), &reference, 1e-4);
            }
        }
    }

    #[test]
    fn ple_nf4_dequant_matches_rust_codec() {
        if !enabled() {
            return;
        }
        use dragha_engine::dtype::{
            decode_nf4_block32_row_into, encode_nf4_block32_row_into, f32_to_f16,
            nf4_block_scales_per_row, nf4_packed_row_bytes,
        };
        let lib = "dragha_engine_ops";
        init(lib);
        type Dequant = unsafe extern "C" fn(
            *const u8, *const u16, *const u16, *mut u16, i32, i32, Stream,
        ) -> i32;
        let dequant = sym::<Dequant>(lib, "qwen_ple_dequant_nf4");
        for cols in [33, 128] {
            let rows = 3;
            let channels: Vec<u8> = (0..cols)
                .flat_map(|c| f32_to_f16(0.5 + (c % 17) as f32 / 16.0).to_le_bytes())
                .collect();
            let mut packed = vec![0u8; rows * nf4_packed_row_bytes(cols)];
            let mut scales = vec![0u8; rows * 2 * nf4_block_scales_per_row(cols)];
            let mut expected = Vec::with_capacity(rows * cols);
            for (row, (packed_row, scale_row)) in packed
                .chunks_exact_mut(nf4_packed_row_bytes(cols))
                .zip(scales.chunks_exact_mut(2 * nf4_block_scales_per_row(cols)))
                .enumerate()
            {
                let source: Vec<f32> = (0..cols)
                    .map(|c| ((c + 7 * row) as i32 % 23 - 11) as f32 / 32.0)
                    .collect();
                let mut decoded = vec![0.0; cols];
                encode_nf4_block32_row_into(&source, &channels, packed_row, scale_row).unwrap();
                decode_nf4_block32_row_into(packed_row, scale_row, &channels, &mut decoded).unwrap();
                expected.extend(decoded.into_iter().map(bf));
            }
            let packed = upload(&packed);
            let scales = upload(&scales);
            let channels = upload(&channels);
            let output = upload(&vec![0u16; rows * cols]);
            err(lib, unsafe {
                dequant(
                    ptr(&packed), ptr(&scales), ptr(&channels), mptr(&output),
                    rows as i32, cols as i32, NULL,
                )
            });
            assert_eq!(download::<u16>(rows * cols, &output), expected);
        }
    }

    #[test]
    fn zero_centered_gated_norm_hc_dilated_conv_and_euclidean_hash() {
        if !enabled(){return;}
        let lib="dragha_engine_ops";init(lib);
        let rows=2;let width=8;let group=4;
        let x:Vec<u16>=(0..rows*width).map(|i|bf(((i%11)as isize-5)as f32*0.2)).collect();let w:Vec<u16>=(0..width).map(|i|bf(-0.5+i as f32*0.07)).collect();
        let mut expected=vec![0u16;x.len()];
        for r in 0..rows{for g in(0..width).step_by(group){let mean=(0..group).map(|j|fb(x[r*width+g+j]).powi(2)).sum::<f32>()/group as f32;let rstd=(mean+1e-6).sqrt().recip();for j in 0..group{let i=r*width+g+j;expected[i]=bf(fb(x[i])*rstd*(1.+fb(w[g+j])));}}}
        let xd=upload(&x);let wd=upload(&w);let yd=upload::<u16>(&vec![0;x.len()]);
        type Norm=unsafe extern "C" fn(*const u16,*const u16,*mut u16,i32,i32,i32,f32,Stream)->i32;
        err(lib,unsafe{sym::<Norm>(lib,"qwen_rmsnorm_bf16")(ptr(&xd),ptr(&wd),mptr(&yd),rows as i32,width as i32,group as i32,1e-6,NULL)});
        assert_eq!(download::<u16>(x.len(),&yd),expected);
        type Gated=unsafe extern "C" fn(*const u16,*const u16,*const u16,*mut u16,i32,i32,f32,Stream)->i32;
        let z:Vec<u16>=(0..x.len()).map(|i|bf(((i%9)as isize-4)as f32*0.15)).collect();let gd=upload(&z);
        err(lib,unsafe{sym::<Gated>(lib,"qwen_rmsnorm_gated_bf16")(ptr(&xd),ptr(&gd),ptr(&wd),mptr(&yd),rows as i32,width as i32,1e-6,NULL)});
        let gateout=download::<u16>(x.len(),&yd);
        for r in 0..rows{let mean=(0..width).map(|j|fb(x[r*width+j]).powi(2)).sum::<f32>()/width as f32;let rr=(mean+1e-6).sqrt().recip();for j in 0..width{let i=r*width+j;let n=bf(fb(x[i])*rr);let weighted=bf(fb(n)*fb(w[j]));assert_eq!(gateout[i],bf(fb(weighted)/(1.+(-fb(z[i])).exp())));}}
        type Hash=unsafe extern "C" fn(*const i64,*const i32,i32,i32,i64,*const i64,*const i64,*const i64,i32,i32,i32,*mut i64,Stream)->i32;
        let hist:[i64;7]=[99,99,1,-7,2,99,4];let ids=[0i32;7];let mult=[3i64,5,7];let offs=[4i64,5];let sizes:[i64;2]=[13,7];let idx=upload::<i64>(&vec![0;8]);
        let hd=upload(&hist);let sd=upload(&ids);let md=upload(&mult);let od=upload(&offs);let vs=upload(&sizes);
        err(lib,unsafe{sym::<Hash>(lib,"qwen_ple_ngram_hash")(ptr(&hd),ptr(&sd),4,2,99,ptr(&md),ptr(&od),ptr(&vs),3,1,2,mptr(&idx),NULL)});
        let got=download::<i64>(8,&idx);
        let mul=|a:i64,b:i64|->i64{(a as i128).wrapping_mul(b as i128)as i64};
        for t in 0..4usize {
            let cur = t + 2;
            for n in 2..=3usize {
                let mut mixed = 0i64;
                for p in 0..n {
                    let src = cur as isize - p as isize;
                    let mut tok = 99i64;
                    let mut valid = src >= 0 && ids[src as usize] == ids[cur];
                    let mut j = src + 1;
                    while valid && j < cur as isize { valid &= hist[j as usize] != 99; j += 1; }
                    if valid && (p == 0 || hist[src as usize] != 99) { tok = hist[src as usize]; }
                    mixed ^= mul(tok, mult[p]);
                }
                let head = n - 2;
                let expected = mixed.rem_euclid(sizes[head]) + offs[head];
                assert_eq!(got[t * 2 + head], expected, "token {t} head {head}");
            }
        }
        let expect0=(mul(2,3)^mul(-7,5)).rem_euclid(13)+4;
        let expect1=(mul(2,3)^mul(-7,5)^mul(1,7)).rem_euclid(7)+5;
        assert_eq!(&got[4..6],[expect0,expect1]);
    }

    #[test]
    fn fused_gdn_matches_reference_before_retrieval_and_update() {
        if !enabled(){return;}
        let lib="dragha_engine_gdn";init(lib);
        type Rec=unsafe extern "C" fn(*const f32,*const f32,*const f32,*const f32,*const f32,*const f32,*const f32,*const f32,*const f32,*mut f32,*mut f32,*mut f32,i32,i32,i32,i32,i32,i32,f32,Stream)->i32;
        let(batch,tokens,qh,vh,kd,vd)=(1,2,2,4,8,8);
        let val:Vec<f32>=(0..10000).map(|i|(((i*29)%31)as isize-15)as f32*0.02).collect();
        fn shape(start:usize,n:usize,all:&[f32])->Vec<f32>{all[start..start+n].to_vec()}
        let q=shape(0,tokens*qh*kd,&val);let k=shape(100,tokens*qh*kd,&val);let v=shape(200,tokens*vh*vd,&val);let z=shape(300,tokens*vh*vd,&val);let a=shape(400,tokens*vh,&val);let b=shape(500,tokens*vh,&val);let al=shape(600,vh,&val);let dt=shape(700,vh,&val);let nw=shape(800,vd,&val);
        let state:Vec<f32>=(0..batch*vh*kd*vd).map(|i|(((i*11)%17)as isize-8)as f32*0.001).collect();let mut original=state.clone();
        let buffers=[upload(&q),upload(&k),upload(&v),upload(&z),upload(&a),upload(&b),upload(&al),upload(&dt),upload(&nw)];let sd=upload(&state);let yd=upload::<f32>(&vec![0.;tokens*vh*vd]);
        err(lib,unsafe{sym::<Rec>(lib,"qwen_gdn_recurrent_step_f32")(ptr(&buffers[0]),ptr(&buffers[1]),ptr(&buffers[2]),ptr(&buffers[3]),ptr(&buffers[4]),ptr(&buffers[5]),ptr(&buffers[6]),ptr(&buffers[7]),ptr(&buffers[8]),mptr(&sd),mptr(&yd), std::ptr::null_mut(),batch as i32,tokens as i32,qh as i32,vh as i32,kd as i32,vd as i32,1e-6,NULL)});
        let got_state=download::<f32>(state.len(),&sd);let got=download::<f32>(tokens*vh*vd,&yd);
        let mut expected=vec![0.;tokens*vh as usize*vd as usize];
        for t in 0..tokens as usize{for h in 0..vh as usize{let q_h=h/(vh/qh)as usize;let qs=(t*qh as usize+q_h)*kd as usize;let vs=(t*vh as usize+h as usize)*vd as usize;let ss=h*kd as usize*vd as usize;let mut ssq=0.;let mut ssk=0.;for j in 0..kd as usize{ssq+=q[qs+j]*q[qs+j];ssk+=k[qs+j]*k[qs+j];}let qn=(ssq+1e-6).sqrt().recip();let kn=(ssk+1e-6).sqrt().recip();
            let xx=a[t*vh as usize+h]+dt[h];let soft=xx.max(0.)+(-xx.abs()).exp().ln_1p();let decay=(-al[h].exp()*soft).exp();let gate=1./(1.+(-b[t*vh as usize+h]).exp());
            for col in 0..vd as usize{let mut mem=0.;for j in 0..kd as usize{mem+=original[ss+j*vd as usize+col]*decay*k[qs+j]*kn;}for j in 0..kd as usize{original[ss+j*vd as usize+col]=original[ss+j*vd as usize+col]*decay+k[qs+j]*kn*(v[vs+col]-mem)*gate;}}
            let mut mean=0.;for col in 0..vd as usize{for j in 0..kd as usize{expected[vs+col]+=original[ss+j*vd as usize+col]*q[qs+j]*qn/(kd as f32).sqrt();}mean+=expected[vs+col]*expected[vs+col];}
            for col in 0..vd as usize{let n=fb(bf(expected[vs+col]/(mean/vd as f32+1e-6).sqrt()));expected[vs+col]=fb(bf(n*nw[col]))/(1.+(-z[vs+col]).exp());}
        }}
        maxerr(&got_state,&original,2e-5);maxerr(&got,&expected,2e-5);
    }

    #[test]
    fn qsa_general_compression_selection_and_gqa() {
        if !enabled(){return;}
        let lib="dragha_engine_attn_qsa";init(lib);
        type Index=unsafe extern "C" fn(*const u16,*const u16,*mut f32,*mut i32,*mut i32,i32,i32,i32,i32,i32,i32,Stream)->i32;
        type Gqa=unsafe extern "C" fn(*const u16,*const u16,*const u16,*const u16,*mut u16,i32,i32,i32,i32,i32,f32,Stream)->i32;
        type Compress=unsafe extern "C" fn(*const u16,*const f32,*const f32,*const u16,*mut f32,*mut i32,*const i32,*mut u16,*mut i32,i32,i32,i32,i32,i32,f32,i32,Stream)->i32;
        let (heads,hd,groups,ratio,top)=(3,64,5,4,3);let q:Vec<u16>=(0..heads*hd).map(|i|bf((((i*7)%23)as isize-11)as f32*0.07)).collect();let k:Vec<u16>=(0..groups*hd).map(|i|bf((((i*13)%29)as isize-14)as f32*0.05)).collect();
        let qd=upload(&q);let kd_=upload(&k);let scores=upload::<f32>(&vec![0.;groups]);let idx=upload::<i32>(&vec![0;top]);let toks=upload::<i32>(&vec![0;top*ratio+3]);
        err(lib,unsafe{sym::<Index>(lib,"qwen_qsa_indexer_topk")(ptr(&qd),ptr(&kd_),mptr(&scores),mptr(&idx),mptr(&toks),heads as i32,hd as i32,groups as i32,ratio as i32,(groups*ratio+3)as i32,top as i32,NULL)});
        let scores:Vec<f32>=download(groups,&scores);let selected:Vec<i32>=download(top,&idx);let tokens:Vec<i32>=download(top*ratio+3,&toks);
        let mut order=Vec::new();for g in 0..groups{let mut score=0.;for h in 0..heads{let mut dot=0.;for j in 0..hd{dot+=fb(q[h*hd+j])*fb(k[g*hd+j]);}score+=dot.max(0.);}score/=(hd as f32).sqrt();assert!((scores[g]-score).abs()<1e-5);order.push((g,score));}
        order.sort_by(|a,b|b.1.total_cmp(&a.1));for (j,(g,_)) in order.into_iter().take(top).enumerate(){assert_eq!(selected[j],g as i32);for r in 0..ratio{assert_eq!(tokens[j*ratio+r]as usize,g*ratio+r);}}
        for i in top*ratio..top*ratio+3{assert_eq!(tokens[i]as usize,groups*ratio+(i-top*ratio));}
        let raw:Vec<u16>=(0..(ratio+2)*hd).map(|i|bf((((i*5)%11)as isize-5)as f32*0.125)).collect();let cos:Vec<f32>=(0..(ratio+2)*hd).map(|i|((i%hd)as f32*0.013).cos()).collect();let sin:Vec<f32>=(0..(ratio+2)*hd).map(|i|if i%hd<32{((i%hd)as f32*0.013).sin()}else{0.}).collect();let nw:Vec<u16>=(0..hd).map(|j|bf((j as isize-32)as f32*0.001)).collect();
        let rd=upload(&raw);let cd=upload(&cos);let sd=upload(&sin);let nd=upload(&nw);let tail=upload::<f32>(&vec![0.;(ratio-1)*3*hd]);let len=upload(&[0i32]);let cu=upload(&[0,(ratio+2)as i32]);let comp=upload::<u16>(&vec![0;hd]);let counts=upload(&[0i32;2]);
        err(lib,unsafe{sym::<Compress>(lib,"qwen_qsa_prepare_compressed_tail_with_base")(ptr(&rd),ptr(&cd),ptr(&sd),ptr(&nd),mptr(&tail),mptr(&len),ptr(&cu),mptr(&comp),mptr(&counts),1,(ratio+2)as i32,hd as i32,ratio as i32,1,1e-6,0,NULL)});
        let produced:Vec<u16>=download(hd,&comp);assert_eq!(download::<i32>(1,&len),[2]);assert_eq!(download::<i32>(2,&counts),[1,0]);
        let mut expected=Vec::new();let mut mean=0.;for j in 0..hd{let m=(0..ratio).map(|p|fb(raw[p*hd+j])).sum::<f32>()/ratio as f32;expected.push(fb(bf(m)));mean+=expected[j]*expected[j];}for j in 0..hd{let rstd=(mean/hd as f32+1e-6).sqrt().recip();let v=fb(bf(expected[j]*rstd*(1.+fb(nw[j]))));let m=(j+32)%64;let mate=fb(bf(expected[m]*rstd*(1.+fb(nw[m]))));let v=if j<32{v*cos[j]-mate*sin[j]}else{v*cos[j]+mate*sin[j]};expected[j]=fb(bf(v));assert!((fb(produced[j])-expected[j]).abs()<1e-7);}
        let(qh,kvh,ql,kvl,d)=(4,2,2,4,16);let qv:Vec<u16>=(0..ql*qh*d).map(|i|bf((((i*3)%17)as isize-8)as f32*0.1)).collect();let kv:Vec<u16>=(0..kvl*kvh*d).map(|i|bf((((i*7)%13)as isize-6)as f32*0.1)).collect();let vv:Vec<u16>=(0..kvl*kvh*d).map(|i|bf((((i*5)%11)as isize-5)as f32*0.12)).collect();let gv:Vec<u16>=(0..ql*qh*d).map(|i|bf((((i*11)%19)as isize-9)as f32*0.05)).collect();
        let a=upload(&qv);let b=upload(&kv);let c=upload(&vv);let dg=upload(&gv);let out=upload::<u16>(&vec![0;ql*qh*d]);
        err(lib,unsafe{sym::<Gqa>(lib,"qwen_qsa_gqa_causal")(ptr(&a),ptr(&b),ptr(&c),ptr(&dg),mptr(&out),qh as i32,kvh as i32,ql as i32,kvl as i32,d as i32,1./(d as f32).sqrt(),NULL)});
        let got=download::<u16>(ql*qh*d,&out);
        for i in 0..ql{for h in 0..qh{let ke=(kvl-ql+i+1).min(kvl);let kh=h/(qh/kvh);let base=(i*qh+h)*d;let mut dot_scores:Vec<f32>=(0..ke).map(|p|{let dot=(0..d).map(|j|fb(qv[base+j])*fb(kv[(p*kvh+kh)*d+j])).sum::<f32>()/(d as f32).sqrt();fb(bf(dot))}).collect();let mx=dot_scores.iter().copied().fold(f32::NEG_INFINITY,f32::max);let den: f32=dot_scores.iter().map(|s|(s-mx).exp()).sum();for j in 0..d{let o=dot_scores.iter().enumerate().map(|(p,s)|(s-mx).exp()*fb(vv[(p*kvh+kh)*d+j])).sum::<f32>()/den/(1.+(-fb(gv[base+j])).exp());assert!((fb(got[base+j])-o).abs()<0.002);}dot_scores.clear();}}
    }

    #[test]
    fn each_library_exposes_a_non_placeholder_device_self_test() {
        if !enabled(){return;}
        for name in ["dragha_engine_gemm_moe","dragha_engine_attn_qsa","dragha_engine_gdn","dragha_engine_ops"] {
            init(name);let trace=upload::<f32>(&vec![0.;4]);let r=unsafe{sym::<F32Fn>(name,&format!("{}_self_test", c_prefix(name)))(mptr(&trace),NULL)};err(name,r);let result=download::<f32>(4,&trace);eprintln!("{name} numeric errors: {result:?}");assert!(result.iter().all(|v| v.is_finite() && v.abs() < 1e-3), "{name} self-test error too large: {result:?}");
        }
        let name="dragha_engine_ep";let f=sym::<unsafe extern "C" fn()->i32>(name,"qwen_ep_nccl_available");let available=unsafe{f()};let code=unsafe{sym::<unsafe extern "C" fn(i32)->i32>(name,"qwen_ep_init")(0)};assert!((available==1&&code==0)||(available==0&&code!=0));
    }

    #[test]
    fn gdn_conv1d_prefill_and_decode_multi_seq() {
        if !enabled(){return;}
        let lib="dragha_engine_gdn";init(lib);
        type Prefill=unsafe extern "C" fn(*const u16,*const u16,*mut f32,*mut u16,*const i32,i32,i32,i32,Stream)->i32;
        type Decode=unsafe extern "C" fn(*const u16,*const u16,*mut f32,*mut u16,i32,i32,Stream)->i32;
        let (seqs, tokens, channels) = (2usize, 5usize, 4usize);
        let cu = [0i32, 3, 5];
        let x: Vec<u16> = (0..tokens * channels).map(|i| bf(((i % 9) as isize - 4) as f32 * 0.125)).collect();
        let w: Vec<u16> = (0..channels * 4).map(|i| bf(((i % 7) as isize - 3) as f32 * 0.25)).collect();
        let mut st: Vec<f32> = (0..seqs * 3 * channels).map(|i| ((i % 11) as isize - 5) as f32 * 0.05).collect();
        let xd = upload(&x); let wd = upload(&w); let sd = upload(&st);
        let cud = upload(&cu); let yd = upload::<u16>(&vec![0; tokens * channels]);
        err(lib, unsafe { sym::<Prefill>(lib, "qwen_gdn_conv1d_prefill")(
            ptr(&xd), ptr(&wd), mptr(&sd), mptr(&yd), ptr(&cud),
            seqs as i32, tokens as i32, channels as i32, NULL,
        )});
        let got_y = download::<u16>(tokens * channels, &yd);
        let got_st = download::<f32>(st.len(), &sd);
        let mut exp_y = vec![0u16; tokens * channels];
        for s in 0..seqs {
            for t in cu[s] as usize..cu[s + 1] as usize {
                for ch in 0..channels {
                    let base = s * 3 * channels + ch;
                    let (h0, h1, h2) = (st[base], st[base + channels], st[base + 2 * channels]);
                    let xv = fb(x[t * channels + ch]);
                    let sum = h0 * fb(w[ch * 4]) + h1 * fb(w[ch * 4 + 1]) + h2 * fb(w[ch * 4 + 2]) + xv * fb(w[ch * 4 + 3]);
                    st[base] = h1; st[base + channels] = h2; st[base + 2 * channels] = xv;
                    exp_y[t * channels + ch] = bf(silu(sum));
                }
            }
        }
        assert_eq!(got_y, exp_y);
        maxerr(&got_st, &st, 1e-6);

        let dx: Vec<u16> = (0..seqs * channels).map(|i| bf(((i % 7) as isize - 2) as f32 * 0.2)).collect();
        let dxd = upload(&dx); let dyd = upload::<u16>(&vec![0; seqs * channels]);
        err(lib, unsafe { sym::<Decode>(lib, "qwen_gdn_conv1d_decode")(
            ptr(&dxd), ptr(&wd), mptr(&sd), mptr(&dyd), seqs as i32, channels as i32, NULL,
        )});
        let got_dy = download::<u16>(seqs * channels, &dyd);
        let got_dst = download::<f32>(st.len(), &sd);
        for s in 0..seqs {
            for ch in 0..channels {
                let base = s * 3 * channels + ch;
                let (h0, h1, h2) = (st[base], st[base + channels], st[base + 2 * channels]);
                let xv = fb(dx[s * channels + ch]);
                let sum = h0 * fb(w[ch * 4]) + h1 * fb(w[ch * 4 + 1]) + h2 * fb(w[ch * 4 + 2]) + xv * fb(w[ch * 4 + 3]);
                st[base] = h1; st[base + channels] = h2; st[base + 2 * channels] = xv;
                assert_eq!(got_dy[s * channels + ch], bf(silu(sum)));
            }
        }
        maxerr(&got_dst, &st, 1e-6);
    }

    #[test]
    fn ops_ple_dilated_conv_hc_and_ple_gate() {
        if !enabled(){return;}
        let lib="dragha_engine_ops";init(lib);
        type PleConv=unsafe extern "C" fn(*const u16,*const u16,*mut f32,*mut u16,*const i32,i32,i32,i32,i32,i32,Stream)->i32;
        type HcInject=unsafe extern "C" fn(*const u16,*const u16,*const f32,*const u16,*mut u16,*mut u16,i32,i32,i32,i32,f32,Stream)->i32;
        type PleGate=unsafe extern "C" fn(*const u16,*const u16,*const u16,*const u16,*mut u16,*mut u16,i32,i32,i32,f32,Stream)->i32;

        // 1. PLE dilated conv1d (k=4, d=3, state_len=9) across 2 sequences including t-9 tap.
        let (seqs, tokens, chs, ksz, dil) = (2usize, 13usize, 4usize, 4usize, 3usize);
        let slen = (ksz - 1) * dil;
        let cu = [0i32, 11, 13];
        let x: Vec<u16> = (0..tokens * chs).map(|i| bf(((i % 9) as isize - 4) as f32 * 0.125)).collect();
        let w: Vec<u16> = (0..chs * ksz).map(|i| bf(((i % 5) as isize - 2) as f32 * 0.25)).collect();
        let mut st: Vec<f32> = (0..seqs * slen * chs).map(|i| ((i % 7) as isize - 3) as f32 * 0.1).collect();
        let xd = upload(&x); let wd = upload(&w); let sd = upload(&st); let cud = upload(&cu);
        let yd = upload::<u16>(&vec![0; tokens * chs]);
        err(lib, unsafe { sym::<PleConv>(lib, "qwen_ple_dilated_conv1d_silu")(
            ptr(&xd), ptr(&wd), mptr(&sd), mptr(&yd), ptr(&cud),
            seqs as i32, tokens as i32, chs as i32, ksz as i32, dil as i32, NULL,
        )});
        let got_y = download::<u16>(tokens * chs, &yd);
        let got_st = download::<f32>(st.len(), &sd);
        for s in 0..seqs {
            for t in cu[s] as usize..cu[s + 1] as usize {
                for ch in 0..chs {
                    let sbase = s * slen * chs;
                    let xv = fb(x[t * chs + ch]);
                    let mut acc = xv * fb(w[ch * ksz + (ksz - 1)]);
                    for tap in 1..ksz {
                        let pos = slen - tap * dil;
                        acc += st[sbase + pos * chs + ch] * fb(w[ch * ksz + (ksz - 1 - tap)]);
                    }
                    for j in 0..slen - 1 { st[sbase + j * chs + ch] = st[sbase + (j + 1) * chs + ch]; }
                    st[sbase + (slen - 1) * chs + ch] = xv;
                    assert!((fb(got_y[t * chs + ch]) - fb(bf(xv + silu(acc)))).abs() <= 1e-2);
                }
            }
        }
        maxerr(&got_st, &st, 1e-6);

        // 2. HC inject and grouped norm.
        let (rows, streams, width, group) = (2usize, 4usize, 8usize, 4usize);
        let h: Vec<u16> = (0..rows * streams * width).map(|i| bf(((i % 13) as isize - 6) as f32 * 0.1)).collect();
        let bo: Vec<u16> = (0..rows * width).map(|i| bf(((i % 7) as isize - 3) as f32 * 0.125)).collect();
        let nw: Vec<u16> = (0..streams * width).map(|i| bf((i as isize - 15) as f32 * 0.02)).collect();
        let inj: Vec<f32> = (0..rows * streams).map(|i| 0.25 * (i + 1) as f32).collect();
        let hd = upload(&h); let bod = upload(&bo); let nwd = upload(&nw); let injd = upload(&inj);
        let hout = upload::<u16>(&vec![0; h.len()]); let hnorm = upload::<u16>(&vec![0; h.len()]);
        err(lib, unsafe { sym::<HcInject>(lib, "qwen_hc_inject_and_norm")(
            ptr(&hd), ptr(&bod), ptr(&injd), ptr(&nwd),
            mptr(&hout), mptr(&hnorm), rows as i32, streams as i32, width as i32, group as i32, 1e-6, NULL,
        )});
        let got_ho = download::<u16>(h.len(), &hout);
        let got_hn = download::<u16>(h.len(), &hnorm);
        for r in 0..rows {
            for s in 0..streams {
                for g in (0..width).step_by(group) {
                    let mut ss = 0.0f32;
                    let mut ho_g = vec![0.0f32; group];
                    for j in 0..group {
                        let col = g + j;
                        let hi = (r * streams + s) * width + col;
                        let v = bf(fb(h[hi]) + inj[r * streams + s] * fb(bo[r * width + col]));
                        assert_eq!(got_ho[hi], v);
                        ho_g[j] = fb(v);
                        ss += ho_g[j] * ho_g[j];
                    }
                    let rstd = (ss / group as f32 + 1e-6).sqrt().recip();
                    for j in 0..group {
                        let col = g + j;
                        let hi = (r * streams + s) * width + col;
                        assert_eq!(got_hn[hi], bf(ho_g[j] * rstd * (1.0 + fb(nw[s * width + col]))));
                    }
                }
            }
        }

        // 3. PLE gate and grouped norm (arbitrary positive width, stream-indexed norm weights).
        let (prows, pstreams, pwidth) = (2usize, 4usize, 2048usize);
        let pk: Vec<u16> = (0..prows * pstreams * pwidth).map(|i| bf(((i % 11) as isize - 5) as f32 * 0.03)).collect();
        let pq: Vec<u16> = (0..prows * pstreams * pwidth).map(|i| bf((((i * 3) % 13) as isize - 6) as f32 * 0.025)).collect();
        let pv: Vec<u16> = (0..prows * pwidth).map(|i| bf(((i % 9) as isize - 4) as f32 * 0.1)).collect();
        let pnw: Vec<u16> = (0..pstreams * pwidth).map(|i| bf(((i % 17) as isize - 8) as f32 * 0.01)).collect();
        let pkd = upload(&pk); let pqd = upload(&pq); let pvd = upload(&pv); let pnwd = upload(&pnw);
        let pgv = upload::<u16>(&vec![0; pk.len()]); let pnorm = upload::<u16>(&vec![0; pk.len()]);
        err(lib, unsafe { sym::<PleGate>(lib, "qwen_ple_gate_and_norm")(
            ptr(&pkd), ptr(&pqd), ptr(&pvd), ptr(&pnwd),
            mptr(&pgv), mptr(&pnorm), prows as i32, pstreams as i32, pwidth as i32, 1e-6, NULL,
        )});
        let got_gv = download::<u16>(pk.len(), &pgv);
        let got_gn = download::<u16>(pk.len(), &pnorm);
        for r in 0..prows {
            for s in 0..pstreams {
                let base = (r * pstreams + s) * pwidth;
                let dot: f32 = (0..pwidth).map(|j| fb(pk[base + j]) * fb(pq[base + j])).sum();
                let scaled = dot / (pwidth as f32).sqrt();
                let ssqrt = scaled.abs().max(1e-6).sqrt().copysign(scaled);
                let gate = sigmoid(ssqrt);
                let mut ss = 0.0f32;
                let mut gv_ref = vec![0.0f32; pwidth];
                for j in 0..pwidth {
                    let gval = bf(gate * fb(pv[r * pwidth + j]));
                    assert!((fb(got_gv[base + j]) - fb(gval)).abs() <= 1e-2);
                    gv_ref[j] = fb(gval);
                    ss += gv_ref[j] * gv_ref[j];
                }
                let rstd = (ss / pwidth as f32 + 1e-6).sqrt().recip();
                for j in 0..pwidth {
                    let exp_n = fb(bf(gv_ref[j] * rstd * (1.0 + fb(pnw[s * pwidth + j]))));
                    assert!((fb(got_gn[base + j]) - exp_n).abs() <= 2e-2);
                }
            }
        }
    }

    #[test]
    fn qsa_multi_seq_and_tail_len_three_compression() {
        if !enabled(){return;}
        let lib="dragha_engine_attn_qsa";init(lib);
        type Compress=unsafe extern "C" fn(*const u16,*const f32,*const f32,*const u16,*mut f32,*mut i32,*const i32,*mut u16,*mut i32,i32,i32,i32,i32,i32,f32,i32,Stream)->i32;
        let (seqs, hd, ratio, group_base, max_groups) = (2usize, 64usize, 4usize, 5i32, 10i32);
        let tokens = 6usize;
        let cu = [0i32, 2, 6];
        let raw: Vec<u16> = (0..tokens * hd).map(|i| bf((((i * 5) % 13) as isize - 6) as f32 * 0.125)).collect();
        let cos: Vec<f32> = (0..tokens * hd).map(|i| ((i % hd) as f32 * 0.017 + (i / hd) as f32 * 0.03).cos()).collect();
        let sin: Vec<f32> = (0..tokens * hd).map(|i| if i % hd < 32 { ((i % hd) as f32 * 0.017 + (i / hd) as f32 * 0.03).sin() } else { 0.0 }).collect();
        let nw: Vec<u16> = (0..hd).map(|j| bf((j as isize - 32) as f32 * 0.002)).collect();
        let mut tail = vec![0.0f32; seqs * (ratio - 1) * 3 * hd];
        let seq0_init_k: Vec<f32> = (0..3 * hd).map(|i| fb(bf((((i * 7) % 11) as isize - 5) as f32 * 0.1))).collect();
        let seq0_init_cos: Vec<f32> = (0..hd).map(|j| (j as f32 * 0.011).cos()).collect();
        let seq0_init_sin: Vec<f32> = (0..hd).map(|j| if j < 32 { (j as f32 * 0.011).sin() } else { 0.0 }).collect();
        for p in 0..3 {
            for j in 0..hd {
                tail[p * 3 * hd + j] = seq0_init_k[p * hd + j];
            }
        }
        for j in 0..hd {
            tail[hd + j] = seq0_init_cos[j];
            tail[2 * hd + j] = seq0_init_sin[j];
        }
        let seq1_init_k: Vec<f32> = (0..hd).map(|j| fb(bf((((j * 3) % 9) as isize - 4) as f32 * 0.15))).collect();
        let seq1_init_cos: Vec<f32> = (0..hd).map(|j| (j as f32 * 0.023).cos()).collect();
        let seq1_init_sin: Vec<f32> = (0..hd).map(|j| if j < 32 { (j as f32 * 0.023).sin() } else { 0.0 }).collect();
        let s1_base = (ratio - 1) * 3 * hd;
        for j in 0..hd {
            tail[s1_base + j] = seq1_init_k[j];
            tail[s1_base + hd + j] = seq1_init_cos[j];
            tail[s1_base + 2 * hd + j] = seq1_init_sin[j];
        }

        let rd = upload(&raw); let cd = upload(&cos); let sd = upload(&sin); let nd = upload(&nw);
        let taild = upload(&tail); let lend = upload(&[3i32, 1]); let cud = upload(&cu);
        let compd = upload::<u16>(&vec![0; max_groups as usize * hd]); let countsd = upload(&[0i32; 4]);
        err(lib, unsafe { sym::<Compress>(lib, "qwen_qsa_prepare_compressed_tail_with_base")(
            ptr(&rd), ptr(&cd), ptr(&sd), ptr(&nd), mptr(&taild),
            mptr(&lend), ptr(&cud), mptr(&compd), mptr(&countsd),
            seqs as i32, tokens as i32, hd as i32, ratio as i32, max_groups, 1e-6, group_base, NULL,
        )});
        assert_eq!(download::<i32>(2, &lend), [1, 1]);
        assert_eq!(download::<i32>(4, &countsd), [1, group_base, 1, group_base + 1]);
        let comp = download::<u16>(max_groups as usize * hd, &compd);

        let check_group = |group_idx: usize, k_rows: [&[f32]; 4], c0: &[f32], s0: &[f32]| {
            let mut mean = vec![0.0f32; hd];
            let mut ss = 0.0f32;
            for j in 0..hd {
                let m = (0..4).map(|p| k_rows[p][j]).sum::<f32>() / 4.0;
                mean[j] = fb(bf(m));
                ss += mean[j] * mean[j];
            }
            let rstd = (ss / hd as f32 + 1e-6).sqrt().recip();
            for j in 0..hd {
                let mut v = fb(bf(mean[j] * rstd * (1.0 + fb(nw[j]))));
                if j < 64 {
                    let mate = (j + 32) % 64;
                    let p = fb(bf(mean[mate] * rstd * (1.0 + fb(nw[mate]))));
                    v = if j < 32 { v * c0[j] - p * s0[j] } else { v * c0[j] + p * s0[j] };
                }
                let got = fb(comp[(group_base as usize + group_idx) * hd + j]);
                assert!((got - fb(bf(v))).abs() < 1e-6, "group {group_idx} dim {j}");
            }
        };

        let raw_f32: Vec<Vec<f32>> = (0..tokens).map(|t| (0..hd).map(|j| fb(raw[t * hd + j])).collect()).collect();
        check_group(0, [&seq0_init_k[0..hd], &seq0_init_k[hd..2 * hd], &seq0_init_k[2 * hd..3 * hd], &raw_f32[0]], &seq0_init_cos, &seq0_init_sin);
        check_group(1, [&seq1_init_k[0..hd], &raw_f32[2], &raw_f32[3], &raw_f32[4]], &seq1_init_cos, &seq1_init_sin);
    }

    #[test]
    fn qsa_paged_indexer_32k_selects_noncontiguous_blocks() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type PagedIndex = unsafe extern "C" fn(
            *const u16, *const u16, *const i32, i32, i32, *const i32, *const i32,
            *mut f32, *mut i32, *mut i32, *mut i32,
            i32, i32, i32, i32, i32, i32, i32, i32, Stream,
        ) -> i32;

        let ctx_len = 32_768usize;
        let ratio = 4usize;
        let block_size = 16usize;
        let idx_rows_per_block = block_size / ratio; // 4
        let groups = ctx_len / ratio; // 8192
        let num_blocks = groups / idx_rows_per_block; // 2048
        let heads = 4usize;
        let hd = 128usize;
        let top_groups = 512usize;
        let sparse_stride = top_groups * ratio + ratio - 1;
        let score_stride = groups + 1;

        // Shuffle physical block IDs in reverse order so non-contiguous paging is exercised.
        let block_table: Vec<i32> = (0..num_blocks as i32).rev().collect();
        let q: Vec<u16> = vec![bf(0.25); heads * hd];
        let mut k_comp = vec![bf(0.0); groups * hd];

        // Plant high dot-product keys at logical group 7500..7504 (near token ~30,000).
        let target_logical_group = 7500usize;
        let phys_blk = block_table[target_logical_group / idx_rows_per_block] as usize;
        let phys_g = phys_blk * idx_rows_per_block + (target_logical_group % idx_rows_per_block);
        for d in 0..hd {
            k_comp[phys_g * hd + d] = bf(2.0);
        }

        let qd = upload(&q);
        let kd = upload(&k_comp);
        let btd = upload(&block_table);
        let ctxd = upload(&[ctx_len as i32]);
        let scores = upload(&vec![0.0f32; score_stride]);
        let sel = upload(&vec![-1i32; top_groups]);
        let toks = upload(&vec![-1i32; sparse_stride]);
        let nsel = upload(&[0i32]);

        err(lib, unsafe {
            sym::<PagedIndex>(lib, "qwen_qsa_indexer_topk_paged")(
                ptr(&qd), ptr(&kd), ptr(&btd), num_blocks as i32, idx_rows_per_block as i32,
                NULL as *const i32, ptr(&ctxd), mptr(&scores), mptr(&sel), mptr(&toks), mptr(&nsel),
                1, heads as i32, hd as i32, ratio as i32, top_groups as i32,
                sparse_stride as i32, score_stride as i32, 2048, NULL,
            )
        });

        let selected = download::<i32>(top_groups, &sel);
        let n_selected = download::<i32>(1, &nsel)[0];
        assert_eq!(n_selected as usize, top_groups * ratio);
        assert_eq!(selected[0], target_logical_group as i32);

        // Multi-query pass (num_queries = 32 -> hits Tensor-Core indexer_score_paged_tiled_kernel).
        let nq = 32usize;
        let q32 = vec![bf(0.25); nq * heads * hd];
        let req32 = vec![0i32; nq];
        let ctx32 = vec![ctx_len as i32; nq];
        let scores32 = upload(&vec![0.0f32; nq * score_stride]);
        let sel32 = upload(&vec![-1i32; nq * top_groups]);
        let toks32 = upload(&vec![-1i32; nq * sparse_stride]);
        let nsel32 = upload(&vec![0i32; nq]);
        let qd32 = upload(&q32);
        let reqd32 = upload(&req32);
        let ctxd32 = upload(&ctx32);
        err(lib, unsafe {
            sym::<PagedIndex>(lib, "qwen_qsa_indexer_topk_paged")(
                ptr(&qd32), ptr(&kd), ptr(&btd), num_blocks as i32, idx_rows_per_block as i32,
                ptr(&reqd32), ptr(&ctxd32), mptr(&scores32), mptr(&sel32), mptr(&toks32), mptr(&nsel32),
                nq as i32, heads as i32, hd as i32, ratio as i32, top_groups as i32,
                sparse_stride as i32, score_stride as i32, 2048, NULL,
            )
        });
        let selected32 = download::<i32>(nq * top_groups, &sel32);
        let n_selected32 = download::<i32>(nq, &nsel32);
        for qi in 0..nq {
            assert_eq!(n_selected32[qi] as usize, top_groups * ratio, "query {qi} count");
            assert_eq!(selected32[qi * top_groups], target_logical_group as i32, "query {qi} top group");
        }
    }
    #[test]
    fn qsa_indexer_async_score_and_1pass_select_match_baseline() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type PagedIndex = unsafe extern "C" fn(
            *const u16, *const u16, *const i32, i32, i32, *const i32, *const i32,
            *mut f32, *mut i32, *mut i32, *mut i32,
            i32, i32, i32, i32, i32, i32, i32, i32, Stream,
        ) -> i32;
        let ratio = 4usize;
        let block_size = 64usize;
        let idx_rows_per_block = block_size / ratio;
        let heads = 4usize;
        let hd = 128usize;
        let top_groups = 512usize;
        let sparse_stride = top_groups * ratio + ratio - 1;
        let score_stride = 8192usize;
        let nq = 257usize;
        let reqs = 2usize;
        let req_boundary = 96usize;
        let ctx_pattern = [1500i32, 2049, 6003, 8195, 8203, 20003];
        let ctx_lens: Vec<i32> = (0..nq).map(|q| ctx_pattern[q % ctx_pattern.len()]).collect();
        let max_groups = ctx_lens.iter().map(|&c| c as usize / ratio).max().unwrap();
        let blocks_per_req = max_groups.div_ceil(idx_rows_per_block);
        let max_blocks_per_seq = blocks_per_req + 7;
        let total_phys_blocks = reqs * blocks_per_req;
        let mut block_tables = vec![-1i32; reqs * max_blocks_per_seq];
        for r in 0..reqs {
            for b in 0..blocks_per_req {
                let phys = r * blocks_per_req + (blocks_per_req - 1 - b);
                block_tables[r * max_blocks_per_seq + b] = phys as i32;
            }
        }
        let row_bytes = 144usize;
        let total_rows = total_phys_blocks * idx_rows_per_block;
        let mut packed = vec![0u8; total_rows * row_bytes];
        for row in 0..total_rows {
            let p = row % 97;
            let code = ((p * 37 + 5) % 127) as i32 - 63;
            let scale = 0.25f32 + ((p * 3) % 7) as f32 * 0.125f32;
            for d in 0..hd {
                packed[row * row_bytes + d] = code as i8 as u8;
            }
            packed[row * row_bytes + hd..row * row_bytes + hd + 4]
                .copy_from_slice(&scale.to_le_bytes());
        }
        let q_head_vals = [0.25f32, -0.125f32, 0.5f32, 0.125f32];
        let mut q1 = vec![0u16; heads * hd];
        for h in 0..heads {
            let v = bf(q_head_vals[h]);
            for d in 0..hd {
                q1[h * hd + d] = v;
            }
        }
        let mut q_all = Vec::with_capacity(nq * heads * hd);
        for _ in 0..nq {
            q_all.extend_from_slice(&q1);
        }
        let req_indices: Vec<i32> = (0..nq)
            .map(|q| if q < req_boundary { 0 } else { 1 })
            .collect();
        let qd = upload(&q_all);
        let kd = upload(&packed);
        let btd = upload(&block_tables);
        let reqd = upload(&req_indices);
        let ctxd = upload(&ctx_lens);

        struct EnvReset;
        impl Drop for EnvReset {
            fn drop(&mut self) {
                std::env::remove_var("DRAGHAENGINE_QSA_SCORE_ASYNC_K");
                std::env::remove_var("DRAGHAENGINE_QSA_SELECT_1PASS");
            }
        }
        let run = |scores: &CudaBuffer, sel: &CudaBuffer, toks: &CudaBuffer, nsel: &CudaBuffer| {
            err(lib, unsafe {
                sym::<PagedIndex>(lib, "qwen_qsa_indexer_topk_paged_int8idx")(
                    ptr(&qd), ptr(&kd), ptr(&btd), max_blocks_per_seq as i32,
                    idx_rows_per_block as i32, ptr(&reqd), ptr(&ctxd),
                    mptr(scores), mptr(sel), mptr(toks), mptr(nsel),
                    nq as i32, heads as i32, hd as i32, ratio as i32, top_groups as i32,
                    sparse_stride as i32, score_stride as i32, 2048, NULL,
                )
            });
        };

        let _env = EnvReset;
        std::env::remove_var("DRAGHAENGINE_QSA_SCORE_ASYNC_K");
        std::env::remove_var("DRAGHAENGINE_QSA_SELECT_1PASS");
        let base_scores_buf = upload(&vec![0.0f32; nq * score_stride]);
        let base_sel_buf = upload(&vec![-1i32; nq * top_groups]);
        let base_toks_buf = upload(&vec![-1i32; nq * sparse_stride]);
        let base_nsel_buf = upload(&vec![0i32; nq]);
        run(&base_scores_buf, &base_sel_buf, &base_toks_buf, &base_nsel_buf);
        let base_scores = download::<f32>(nq * score_stride, &base_scores_buf);
        let base_sel = download::<i32>(nq * top_groups, &base_sel_buf);
        let base_toks = download::<i32>(nq * sparse_stride, &base_toks_buf);
        let base_nsel = download::<i32>(nq, &base_nsel_buf);

        std::env::set_var("DRAGHAENGINE_QSA_SCORE_ASYNC_K", "1");
        std::env::set_var("DRAGHAENGINE_QSA_SELECT_1PASS", "1");
        let cand_scores_buf = upload(&vec![0.0f32; nq * score_stride]);
        let cand_sel_buf = upload(&vec![-1i32; nq * top_groups]);
        let cand_toks_buf = upload(&vec![-1i32; nq * sparse_stride]);
        let cand_nsel_buf = upload(&vec![0i32; nq]);
        run(&cand_scores_buf, &cand_sel_buf, &cand_toks_buf, &cand_nsel_buf);
        let cand_scores = download::<f32>(nq * score_stride, &cand_scores_buf);
        let cand_sel = download::<i32>(nq * top_groups, &cand_sel_buf);
        let cand_toks = download::<i32>(nq * sparse_stride, &cand_toks_buf);
        let cand_nsel = download::<i32>(nq, &cand_nsel_buf);

        for i in 0..base_scores.len() {
            assert_eq!(
                cand_scores[i].to_bits(),
                base_scores[i].to_bits(),
                "score mismatch at flat index {i}"
            );
        }
        assert_eq!(cand_sel, base_sel, "selected_groups mismatch");
        assert_eq!(cand_toks, base_toks, "token_indices mismatch");
        assert_eq!(cand_nsel, base_nsel, "num_selected_tokens mismatch");

        let ordered_u32 = |x: f32| -> u32 {
            if x.is_nan() {
                0u32
            } else if x == 0.0f32 {
                0x8000_0000u32
            } else {
                let bits = x.to_bits();
                if (bits & 0x8000_0000u32) != 0 {
                    !bits
                } else {
                    bits | 0x8000_0000u32
                }
            }
        };
        for &qi in &[0usize, 1, 2, 3, 4, 5, 96, 130, 256] {
            let ctx = ctx_lens[qi] as usize;
            let groups = ctx / ratio;
            if ctx > 2048 && groups > top_groups {
                let row = &base_scores[qi * score_stride..qi * score_stride + groups];
                let mut pairs: Vec<(u32, i32)> = (0..groups)
                    .map(|g| (ordered_u32(row[g]), g as i32))
                    .collect();
                pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let expected: Vec<i32> = pairs.into_iter().take(top_groups).map(|(_, g)| g).collect();
                assert_eq!(
                    &base_sel[qi * top_groups..(qi + 1) * top_groups],
                    expected.as_slice(),
                    "CPU top-k mismatch for query {qi}"
                );
                assert_eq!(
                    base_nsel[qi] as usize,
                    top_groups * ratio + (ctx - groups * ratio),
                    "num_selected mismatch for query {qi}"
                );
            } else {
                assert_eq!(base_nsel[qi] as usize, ctx, "bypass count mismatch for query {qi}");
            }
        }
    }

    #[test]
    fn qsa_indexer_int8_scores_match_bf16_and_host_dequant() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type Index = unsafe extern "C" fn(*const u16, *const u16, *mut f32, *mut i32, *mut i32, i32, i32, i32, i32, i32, i32, Stream) -> i32;
        let (heads, hd, groups, ratio, top) = (4usize, 128usize, 64usize, 4usize, 16usize);
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let q: Vec<f32> = (0..heads * hd).map(|_| rnd()).collect();
        let k: Vec<f32> = (0..groups * hd).map(|_| rnd()).collect();
        let q_bf: Vec<u16> = q.iter().map(|v| bf(*v)).collect();
        let k_bf: Vec<u16> = k.iter().map(|v| bf(*v)).collect();
        // Host-pack INT8 rows exactly as the Sprint 35.3 probe quantizer:
        // per-row amax/127 scale, round-ties-even, clip +-127, inline F32 scale.
        let row_bytes = 144usize;
        let mut packed = vec![0u8; groups * row_bytes];
        let mut deq = vec![0f32; groups * hd];
        for g in 0..groups {
            let row = &k[g * hd..(g + 1) * hd];
            let amax = row.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = amax / 127.0;
            for j in 0..hd {
                let code = if scale == 0.0 { 0.0 } else { (row[j] / scale).clamp(-127.0, 127.0).round_ties_even() };
                packed[g * row_bytes + j] = code as i8 as u8;
                deq[g * hd + j] = code * scale;
            }
            packed[g * row_bytes + 128..g * row_bytes + 132].copy_from_slice(&scale.to_le_bytes());
        }
        let qd = upload(&q_bf);
        let kd_bf = upload(&k_bf);
        let kd_i8 = upload(&packed);
        let causal = (groups * ratio + 3) as i32;
        let run = |kbuf: &CudaBuffer, sym_name: &str| -> (Vec<f32>, Vec<i32>) {
            let scores = upload::<f32>(&vec![0.; groups]);
            let idx = upload::<i32>(&vec![0; top]);
            let toks = upload::<i32>(&vec![0; top * ratio + 3]);
            err(lib, unsafe {
                sym::<Index>(lib, sym_name)(
                    ptr(&qd), ptr(kbuf), mptr(&scores), mptr(&idx), mptr(&toks),
                    heads as i32, hd as i32, groups as i32, ratio as i32, causal, top as i32, NULL,
                )
            });
            (download(groups, &scores), download(top, &idx))
        };
        let (scores_bf, sel_bf) = run(&kd_bf, "qwen_qsa_indexer_topk");
        let (scores_i8, sel_i8) = run(&kd_i8, "qwen_qsa_indexer_topk_int8idx");
        // Kernel INT8 scores must match host dequantized reference tightly.
        for g in 0..groups {
            let mut score = 0f32;
            for h in 0..heads {
                let mut dot = 0f32;
                for j in 0..hd {
                    dot += fb(q_bf[h * hd + j]) * deq[g * hd + j];
                }
                score += dot.max(0.);
            }
            score /= (hd as f32).sqrt();
            assert!((scores_i8[g] - score).abs() < 1e-3, "group {g}: kernel {} host {}", scores_i8[g], score);
        }
        // Selection agreement with BF16 reference (probe-measured recall class).
        let inter = sel_i8.iter().filter(|s| sel_bf.contains(s)).count();
        assert!(inter >= top - 2, "selection overlap {inter}/{top}");
        let _ = scores_bf;
    }

    #[test]
    fn qsa_indexer_int8_paged_matches_bf16() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type PagedIndex = unsafe extern "C" fn(
            *const u16, *const u16, *const i32, i32, i32, *const i32, *const i32,
            *mut f32, *mut i32, *mut i32, *mut i32,
            i32, i32, i32, i32, i32, i32, i32, i32, Stream,
        ) -> i32;
        let ctx_len = 32_768usize;
        let ratio = 4usize;
        let idx_rows_per_block = 4usize;
        let groups = ctx_len / ratio;
        let num_blocks = groups / idx_rows_per_block;
        let heads = 4usize;
        let hd = 128usize;
        let top_groups = 512usize;
        let sparse_stride = top_groups * ratio + ratio - 1;
        let score_stride = groups + 1;
        let block_table: Vec<i32> = (0..num_blocks as i32).rev().collect();
        let q: Vec<u16> = vec![bf(0.25); heads * hd];
        let target_logical_group = 7500usize;
        let phys_g = block_table[target_logical_group / idx_rows_per_block] as usize * idx_rows_per_block
            + (target_logical_group % idx_rows_per_block);
        let run_paged = |packed: Option<&Vec<u8>>, k_bf: &[u16]| -> Vec<i32> {
            let kd = match packed {
                Some(p) => upload(p),
                None => upload(k_bf),
            };
            let qd = upload(&q);
            let btd = upload(&block_table);
            let ctxd = upload(&[ctx_len as i32]);
            let scores = upload(&vec![0.0f32; score_stride]);
            let sel = upload(&vec![-1i32; top_groups]);
            let toks = upload(&vec![-1i32; sparse_stride]);
            let nsel = upload(&[0i32]);
            let sym_name = if packed.is_some() { "qwen_qsa_indexer_topk_paged_int8idx" } else { "qwen_qsa_indexer_topk_paged" };
            err(lib, unsafe {
                sym::<PagedIndex>(lib, sym_name)(
                    ptr(&qd), ptr(&kd), ptr(&btd), num_blocks as i32, idx_rows_per_block as i32,
                    NULL as *const i32, ptr(&ctxd), mptr(&scores), mptr(&sel), mptr(&toks), mptr(&nsel),
                    1, heads as i32, hd as i32, ratio as i32, top_groups as i32,
                    sparse_stride as i32, score_stride as i32, 2048, NULL,
                )
            });
            let selected = download::<i32>(top_groups, &sel);
            assert_eq!(download::<i32>(1, &nsel)[0] as usize, top_groups * ratio);
            selected
        };
        let mut k_bf = vec![bf(0.0); groups * hd];
        for d in 0..hd {
            k_bf[phys_g * hd + d] = bf(2.0);
        }
        let sel_bf = run_paged(None, &k_bf);
        assert_eq!(sel_bf[0], target_logical_group as i32);
        // INT8-pack the same rows (all-zero rows pack to zero codes/scale 0;
        // the planted row packs to exact 127s at scale 2/127).
        let row_bytes = 144usize;
        let mut packed = vec![0u8; groups * row_bytes];
        for (g, chunk) in k_bf.chunks_exact(hd).enumerate() {
            let vals: Vec<f32> = chunk.iter().map(|w| fb(*w)).collect();
            let amax = vals.iter().fold(0f32, |a, v| a.max(v.abs()));
            let scale = amax / 127.0;
            for j in 0..hd {
                let code = if scale == 0.0 { 0.0 } else { (vals[j] / scale).clamp(-127.0, 127.0).round_ties_even() };
                packed[g * row_bytes + j] = code as i8 as u8;
            }
            packed[g * row_bytes + 128..g * row_bytes + 132].copy_from_slice(&scale.to_le_bytes());
        }
        let sel_i8 = run_paged(Some(&packed), &k_bf);
        assert_eq!(sel_i8[0], target_logical_group as i32);

        // Multi-query pass (num_queries = 32 with req_indices -> tiled/opt
        // score kernels): INT8 staging must select the same planted group.
        let nq = 32usize;
        let q32: Vec<u16> = vec![bf(0.25); nq * heads * hd];
        let qd32 = upload(&q32);
        let kd32 = upload(&packed);
        let btd32 = upload(&block_table);
        let req32 = vec![0i32; nq];
        let reqd32 = upload(&req32);
        let ctx32 = vec![ctx_len as i32; nq];
        let ctxd32 = upload(&ctx32);
        let scores32 = upload(&vec![0.0f32; nq * score_stride]);
        let sel32 = upload(&vec![-1i32; nq * top_groups]);
        let toks32 = upload(&vec![-1i32; nq * sparse_stride]);
        let nsel32 = upload(&vec![0i32; nq]);
        err(lib, unsafe {
            sym::<PagedIndex>(lib, "qwen_qsa_indexer_topk_paged_int8idx")(
                ptr(&qd32), ptr(&kd32), ptr(&btd32), num_blocks as i32, idx_rows_per_block as i32,
                ptr(&reqd32), ptr(&ctxd32), mptr(&scores32), mptr(&sel32), mptr(&toks32), mptr(&nsel32),
                nq as i32, heads as i32, hd as i32, ratio as i32, top_groups as i32,
                sparse_stride as i32, score_stride as i32, 2048, NULL,
            )
        });
        let selected32 = download::<i32>(nq * top_groups, &sel32);
        let n_selected32 = download::<i32>(nq, &nsel32);
        for qi in 0..nq {
            assert_eq!(n_selected32[qi] as usize, top_groups * ratio, "query {qi} count");
            assert_eq!(selected32[qi * top_groups], target_logical_group as i32, "query {qi} top group");
        }
    }

    #[test]
    fn qsa_paged_indexer_425k_multicta_bit_exact_and_ties() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type PagedIndex = unsafe extern "C" fn(
            *const u16, *const u16, *const i32, i32, i32, *const i32, *const i32,
            *mut f32, *mut i32, *mut i32, *mut i32,
            i32, i32, i32, i32, i32, i32, i32, i32, Stream,
        ) -> i32;

        // Helper matching float_to_ordered_u32 + ascending group_idx tie-breaking.
        let ordered_u32 = |x: f32| -> u32 {
            if x.is_nan() {
                0u32
            } else if x == 0.0f32 {
                0x8000_0000u32
            } else {
                let bits = x.to_bits();
                if (bits & 0x8000_0000u32) != 0 {
                    !bits
                } else {
                    bits | 0x8000_0000u32
                }
            }
        };
        let cpu_topk = |scores: &[f32], groups: usize, top_k: usize| -> Vec<i32> {
            let mut pairs: Vec<(u32, i32)> = (0..groups)
                .map(|g| (ordered_u32(scores[g]), g as i32))
                .collect();
            pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            pairs.into_iter().take(top_k).map(|(_, g)| g).collect()
        };

        let ratio = 4usize;
        let block_size = 64usize;
        let idx_rows_per_block = block_size / ratio; // 16
        let heads = 4usize;
        let hd = 128usize;
        let top_groups = 512usize;
        let sparse_stride = top_groups * ratio + ratio - 1;
        // Static 1M-context graph score_stride (262,144) to exercise dynamic context_lens scaling.
        let score_stride = 262_144usize;

        let ctx_425k = 425_003usize; // non-multiple of compress_ratio -> 3 tail tokens
        let groups_425k = ctx_425k / ratio; // 106,250
        let blocks_425k = groups_425k.div_ceil(idx_rows_per_block); // 6,641

        let ctx_tie = 262_147usize; // 65,536 groups + 3 tail tokens (massive exact ties -> DoneExactManyTies)
        let groups_tie = ctx_tie / ratio; // 65,536
        let blocks_tie = groups_tie.div_ceil(idx_rows_per_block); // 4,096
        let total_phys_blocks = blocks_425k + blocks_tie;

        // Per-head constant BF16 query values so CPU reference dot products are exact and O(1)/group.
        let q_head_vals = [0.25f32, -0.125f32, 0.5f32, 0.125f32];
        let mut q1 = vec![0u16; heads * hd];
        for h in 0..heads {
            let v = bf(q_head_vals[h]);
            for d in 0..hd {
                q1[h * hd + d] = v;
            }
        }
        let expected_score_for_k = |k_bf16: u16| -> f32 {
            let kv = fb(k_bf16);
            let mut dot = 0.0f32;
            for &qv in &q_head_vals {
                let part = fb(bf(qv)) * kv * (hd as f32);
                if part > 0.0f32 {
                    dot += part;
                }
            }
            dot / (hd as f32).sqrt()
        };

        // Reversed non-contiguous block table for 425K sequence.
        let bt_425k: Vec<i32> = (0..blocks_425k as i32).rev().collect();
        let mut k_comp = vec![bf(0.0); total_phys_blocks * idx_rows_per_block * hd];

        // Fill blocks 0..blocks_425k with:
        // - continuous background scores across all 106,250 groups,
        // - 300 distinct high-score groups spread from start to end of 425K,
        // - 450 exact-tie boundary groups (exercises exact smallest-group_idx tie-breaking in final_select!).
        let mut k_val_425k = vec![bf(0.0); groups_425k];
        for g in 0..groups_425k {
            let v = (((g * 37 + 11) % 64) as f32) * 0.0078125f32;
            k_val_425k[g] = bf(v);
        }
        for i in 0..300usize {
            let g = (i * 353 + 19) % groups_425k;
            k_val_425k[g] = bf(1.5f32 + (i as f32) * 0.015625f32);
        }
        // Boundary tie cohort: 450 groups all at exact BF16 1.0f32 (only top 212 of them fit into top-512!).
        for i in 0..450usize {
            let g = (i * 233 + 5) % groups_425k;
            if fb(k_val_425k[g]) < 1.0f32 {
                k_val_425k[g] = bf(1.0f32);
            }
        }
        // Ensure last logical group is also hot to verify tail-of-425K coverage.
        k_val_425k[groups_425k - 1] = bf(8.0f32);

        for g in 0..groups_425k {
            let phys_blk = bt_425k[g / idx_rows_per_block] as usize;
            let phys_g = phys_blk * idx_rows_per_block + (g % idx_rows_per_block);
            let kv = k_val_425k[g];
            let row = &mut k_comp[phys_g * hd..(phys_g + 1) * hd];
            row.fill(kv);
        }

        // Fill blocks blocks_425k..total_phys_blocks for Query 3 (massive ties: 12 hot groups + 65,524 zeros).
        let bt_tie: Vec<i32> = (0..blocks_tie as i32)
            .rev()
            .map(|b| b + blocks_425k as i32)
            .collect();
        let tie_hot_groups = [17usize, 1024, 9999, 20_000, 32_768, 44_444, 55_555, 65_530, 65_531, 65_532, 65_534, 65_535];
        for (rank, &g) in tie_hot_groups.iter().enumerate() {
            let phys_blk = bt_tie[g / idx_rows_per_block] as usize;
            let phys_g = phys_blk * idx_rows_per_block + (g % idx_rows_per_block);
            let kv = bf(2.0f32 + (rank as f32) * 0.25f32);
            k_comp[phys_g * hd..(phys_g + 1) * hd].fill(kv);
        }

        let kd = upload(&k_comp);

        // --- Part A: num_queries = 1 at 425K context (run twice to verify replay/reset invariance) ---
        let qd1 = upload(&q1);
        let btd1 = upload(&bt_425k);
        let ctxd1 = upload(&[ctx_425k as i32]);
        let scores1 = upload(&vec![0.0f32; score_stride]);
        let sel1 = upload(&vec![-1i32; top_groups]);
        let toks1 = upload(&vec![-1i32; sparse_stride]);
        let nsel1 = upload(&[0i32]);

        for _replay in 0..2 {
            err(lib, unsafe {
                sym::<PagedIndex>(lib, "qwen_qsa_indexer_topk_paged")(
                    ptr(&qd1), ptr(&kd), ptr(&btd1), blocks_425k as i32, idx_rows_per_block as i32,
                    NULL as *const i32, ptr(&ctxd1), mptr(&scores1), mptr(&sel1), mptr(&toks1), mptr(&nsel1),
                    1, heads as i32, hd as i32, ratio as i32, top_groups as i32,
                    sparse_stride as i32, score_stride as i32, 2048, NULL,
                )
            });
        }

        let gpu_scores1 = download::<f32>(groups_425k, &scores1);
        let gpu_sel1 = download::<i32>(top_groups, &sel1);
        let gpu_toks1 = download::<i32>(sparse_stride, &toks1);
        let gpu_nsel1 = download::<i32>(1, &nsel1)[0] as usize;

        assert_eq!(gpu_nsel1, top_groups * ratio + (ctx_425k - groups_425k * ratio));
        let cpu_scores1: Vec<f32> = (0..groups_425k).map(|g| expected_score_for_k(k_val_425k[g])).collect();
        for g in 0..groups_425k {
            assert!(
                (gpu_scores1[g] - cpu_scores1[g]).abs() <= 1e-4,
                "425K score mismatch at group {g}: gpu={} cpu={}",
                gpu_scores1[g],
                cpu_scores1[g]
            );
        }
        let expected_sel1 = cpu_topk(&gpu_scores1, groups_425k, top_groups);
        assert_eq!(gpu_sel1, expected_sel1, "425K single-query selected_groups must be bit-exact");
        assert_eq!(gpu_sel1[0], (groups_425k - 1) as i32);
        for (j, &g) in expected_sel1.iter().enumerate() {
            for r in 0..ratio {
                assert_eq!(gpu_toks1[j * ratio + r], g * (ratio as i32) + (r as i32));
            }
        }
        for t in 0..(ctx_425k - groups_425k * ratio) {
            assert_eq!(gpu_toks1[top_groups * ratio + t], (groups_425k * ratio + t) as i32);
        }

        // --- Part B: Heterogeneous num_queries = 4 decode batch (req_indices = NULL) ---
        // q0: dense bypass (1500 <= 2048)
        // q1: small direct (6003 -> 1500 groups <= 2048)
        // q2: large 425K continuous + boundary ties (106,250 groups)
        // q3: large massive-tie adversarial case (65,536 groups, 65,524 identical zeros -> DoneExactManyTies)
        let nq = 4usize;
        let ctx_batch = [1500i32, 6003i32, ctx_425k as i32, ctx_tie as i32];
        let mut q4 = Vec::with_capacity(nq * heads * hd);
        for _ in 0..nq {
            q4.extend_from_slice(&q1);
        }
        let max_blks = blocks_425k;
        let mut bt4 = vec![-1i32; nq * max_blks];
        bt4[0..blocks_425k].copy_from_slice(&bt_425k);
        bt4[max_blks..max_blks + blocks_425k].copy_from_slice(&bt_425k);
        bt4[2 * max_blks..2 * max_blks + blocks_425k].copy_from_slice(&bt_425k);
        bt4[3 * max_blks..3 * max_blks + blocks_tie].copy_from_slice(&bt_tie);

        let qd4 = upload(&q4);
        let btd4 = upload(&bt4);
        let ctxd4 = upload(&ctx_batch);
        let scores4 = upload(&vec![0.0f32; nq * score_stride]);
        let sel4 = upload(&vec![-1i32; nq * top_groups]);
        let toks4 = upload(&vec![-1i32; nq * sparse_stride]);
        let nsel4 = upload(&vec![0i32; nq]);

        err(lib, unsafe {
            sym::<PagedIndex>(lib, "qwen_qsa_indexer_topk_paged")(
                ptr(&qd4), ptr(&kd), ptr(&btd4), max_blks as i32, idx_rows_per_block as i32,
                NULL as *const i32, ptr(&ctxd4), mptr(&scores4), mptr(&sel4), mptr(&toks4), mptr(&nsel4),
                nq as i32, heads as i32, hd as i32, ratio as i32, top_groups as i32,
                sparse_stride as i32, score_stride as i32, 2048, NULL,
            )
        });

        let gpu_scores4 = download::<f32>(nq * score_stride, &scores4);
        let gpu_sel4 = download::<i32>(nq * top_groups, &sel4);
        let gpu_toks4 = download::<i32>(nq * sparse_stride, &toks4);
        let gpu_nsel4 = download::<i32>(nq, &nsel4);

        // q0: bypass
        assert_eq!(gpu_nsel4[0], 1500);

        // q1: small direct (groups = 1500)
        let g1 = (ctx_batch[1] as usize) / ratio;
        assert_eq!(gpu_nsel4[1] as usize, top_groups * ratio + (ctx_batch[1] as usize - g1 * ratio));
        let exp_sel_q1 = cpu_topk(&gpu_scores4[score_stride..score_stride + g1], g1, top_groups);
        assert_eq!(&gpu_sel4[top_groups..2 * top_groups], exp_sel_q1.as_slice(), "q1 SmallDirect bit-exact");

        // q2: 425K large continuous + boundary ties
        assert_eq!(gpu_nsel4[2] as usize, top_groups * ratio + (ctx_425k - groups_425k * ratio));
        let exp_sel_q2 = cpu_topk(&gpu_scores4[2 * score_stride..2 * score_stride + groups_425k], groups_425k, top_groups);
        assert_eq!(&gpu_sel4[2 * top_groups..3 * top_groups], exp_sel_q2.as_slice(), "q2 425K bit-exact");

        // q3: massive exact ties (12 hot groups descending + 500 smallest non-hot indices starting at 0!)
        assert_eq!(gpu_nsel4[3] as usize, top_groups * ratio + (ctx_tie - groups_tie * ratio));
        let exp_sel_q3 = cpu_topk(&gpu_scores4[3 * score_stride..3 * score_stride + groups_tie], groups_tie, top_groups);
        assert_eq!(&gpu_sel4[3 * top_groups..4 * top_groups], exp_sel_q3.as_slice(), "q3 ManyTies bit-exact");
        // Verify the 12 hot groups come first in reverse rank order, followed by 0, 1, ..., 16, 18, ...
        for (rank, &g) in tie_hot_groups.iter().rev().enumerate() {
            assert_eq!(gpu_sel4[3 * top_groups + rank], g as i32);
        }
        assert_eq!(gpu_sel4[3 * top_groups + 12], 0);
        assert_eq!(gpu_sel4[3 * top_groups + 12 + 17], 18);
        for t in 0..(ctx_tie - groups_tie * ratio) {
            assert_eq!(gpu_toks4[3 * sparse_stride + top_groups * ratio + t], (groups_tie * ratio + t) as i32);
        }
    }

    #[test]
    fn qsa_sparse_per_query_gqa_tc_matches_reference() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type PrefillFa4 = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *mut u16,
            *const i32, *const i32, *const i32, i32, i32,
            *const i32, *const i32, i32, i32,
            i32, i32, i32, i32, f32, f32, i32, Stream,
        ) -> i32;

        let batch = 1usize;
        let seqlen_q = 4usize;
        let seqlen_kv = 64usize;
        let block_size = 16usize;
        let max_blocks = 4usize;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let hd = 128usize;
        let sparse_stride = 20usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let block_table = vec![2i32, 0, 3, 1];
        let cu_q = vec![0i32, seqlen_q as i32];
        let cu_kv = vec![seqlen_kv as i32];

        let q: Vec<u16> = (0..seqlen_q * q_heads * hd)
            .map(|i| bf((((i * 7) % 19) as isize - 9) as f32 * 0.08))
            .collect();
        let k_cache: Vec<u16> = (0..max_blocks * block_size * kv_heads * hd)
            .map(|i| bf((((i * 11 + 3) % 23) as isize - 11) as f32 * 0.07))
            .collect();
        let v_cache: Vec<u16> = (0..max_blocks * block_size * kv_heads * hd)
            .map(|i| bf((((i * 5 + 1) % 17) as isize - 8) as f32 * 0.09))
            .collect();
        let gate: Vec<u16> = (0..seqlen_q * q_heads * hd)
            .map(|i| bf((((i * 3) % 15) as isize - 7) as f32 * 0.1))
            .collect();

        let mut token_indices = vec![-1i32; seqlen_q * sparse_stride];
        let num_selected = vec![20i32; seqlen_q];
        for ql in 0..seqlen_q {
            let max_k = seqlen_kv - seqlen_q + ql;
            for p in 0..20 {
                token_indices[ql * sparse_stride + p] = ((p * 3 + ql) % (max_k + 1)) as i32;
            }
        }

        let qd = upload(&q);
        let kd = upload(&k_cache);
        let vd = upload(&v_cache);
        let gd = upload(&gate);
        let od = upload(&vec![0u16; seqlen_q * q_heads * hd]);
        let cuqd = upload(&cu_q);
        let cukvd = upload(&cu_kv);
        let btd = upload(&block_table);
        let tidxd = upload(&token_indices);
        let nseld = upload(&num_selected);

        err(lib, unsafe {
            sym::<PrefillFa4>(lib, "qwen_qsa_prefill_fa4")(
                ptr(&qd), ptr(&kd), ptr(&vd), ptr(&gd), mptr(&od),
                ptr(&cuqd), ptr(&cukvd), ptr(&btd), max_blocks as i32, block_size as i32,
                ptr(&tidxd), ptr(&nseld), sparse_stride as i32, 1,
                batch as i32, q_heads as i32, kv_heads as i32, hd as i32,
                scale, 8.0, 8, NULL,
            )
        });
        let got = download::<u16>(seqlen_q * q_heads * hd, &od);

        let gqa = q_heads / kv_heads;
        let mut max_diff = 0.0f32;
        for ql in 0..seqlen_q {
            let q_align = ql + (seqlen_kv - seqlen_q);
            for hq in 0..q_heads {
                let hkv = hq / gqa;
                let q_off = (ql * q_heads + hq) * hd;
                let mut scores = vec![0.0f32; 20];
                let mut mx = f32::NEG_INFINITY;
                for p in 0..20 {
                    let kl = token_indices[ql * sparse_stride + p] as usize;
                    assert!(kl <= q_align);
                    let phys_tok = (block_table[kl / block_size] as usize) * block_size + (kl % block_size);
                    let k_off = (phys_tok * kv_heads + hkv) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += fb(q[q_off + d]) * fb(k_cache[k_off + d]);
                    }
                    scores[p] = dot * scale;
                    mx = mx.max(scores[p]);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for p in 0..20 {
                        let kl = token_indices[ql * sparse_stride + p] as usize;
                        let phys_tok = (block_table[kl / block_size] as usize) * block_size + (kl % block_size);
                        let v_off = (phys_tok * kv_heads + hkv) * hd;
                        acc += (exps[p] / denom) * fb(v_cache[v_off + d]);
                    }
                    let expected = acc * sigmoid(fb(gate[q_off + d]));
                    let actual = fb(got[q_off + d]);
                    max_diff = max_diff.max((actual - expected).abs());
                }
            }
        }
        assert!(max_diff <= 2e-2, "qsa_sparse_per_query_gqa_tc max_diff={max_diff}");
    }

    #[test]
    fn nvfp4_moe_prefill_tc_matches_reference() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_gemm_moe";
        init(lib);
        type QuantNvfp4 = unsafe extern "C" fn(
            *const u8, *const f32, *mut u8, *mut u8, *mut f32,
            i32, i32, i32, i32, Stream,
        ) -> i32;
        type MoeNvfp4Fwd = unsafe extern "C" fn(
            *const c_void, *const u8, *const u8, *const f32,
            *const u8, *const u8, *const f32, *const i32, *const f32, *mut c_void,
            i32, i32, i32, i32, i32, i32, i32, *mut c_void, usize, Stream,
        ) -> i32;

        let tokens = 32usize;
        let h = 256usize;
        let inter = 128usize;
        let num_experts = 4usize;
        let top_k = 2usize;

        // Deterministic normal-magnitude FP8 E4M3 weights (0x38..0x47 -> 1.0..3.75 with sign).
        let w13_fp8: Vec<u8> = (0..num_experts * (2 * inter) * h)
            .map(|i| (0x38u8 + ((i * 7 + 3) % 16) as u8) | if (i & 1) == 0 { 0 } else { 0x80 })
            .collect();
        let w13_sf = vec![0.5f32; num_experts * ((2 * inter).div_ceil(128)) * (h.div_ceil(128))];
        let w2_fp8: Vec<u8> = (0..num_experts * h * inter)
            .map(|i| (0x38u8 + ((i * 11 + 5) % 16) as u8) | if (i % 3) == 0 { 0 } else { 0x80 })
            .collect();
        let w2_sf = vec![0.5f32; num_experts * (h.div_ceil(128)) * (inter.div_ceil(128))];

        let w13_fp8_d = upload(&w13_fp8);
        let w13_sf_d = upload(&w13_sf);
        let w2_fp8_d = upload(&w2_fp8);
        let w2_sf_d = upload(&w2_sf);

        let w13_fp4_d = upload(&vec![0u8; num_experts * (2 * inter) * (h / 2)]);
        let w13_bs_d = upload(&vec![0u8; num_experts * (2 * inter) * (h / 16)]);
        let w13_gs_d = upload(&vec![0.0f32; num_experts * 2]);
        let w2_fp4_d = upload(&vec![0u8; num_experts * h * (inter / 2)]);
        let w2_bs_d = upload(&vec![0u8; num_experts * h * (inter / 16)]);
        let w2_gs_d = upload(&vec![0.0f32; num_experts]);

        let qfn = sym::<QuantNvfp4>(lib, "qwen_quantize_moe_fp8_to_nvfp4");
        err(lib, unsafe {
            qfn(
                ptr(&w13_fp8_d), ptr(&w13_sf_d), mptr(&w13_fp4_d), mptr(&w13_bs_d), mptr(&w13_gs_d),
                num_experts as i32, (2 * inter) as i32, h as i32, 2, NULL,
            )
        });
        err(lib, unsafe {
            qfn(
                ptr(&w2_fp8_d), ptr(&w2_sf_d), mptr(&w2_fp4_d), mptr(&w2_bs_d), mptr(&w2_gs_d),
                num_experts as i32, h as i32, inter as i32, 1, NULL,
            )
        });

        let act: Vec<u16> = (0..tokens * h)
            .map(|i| bf((((i * 5) % 13) as isize - 6) as f32 * 0.2))
            .collect();
        let topk_idx: Vec<i32> = (0..tokens)
            .flat_map(|t| [((t % num_experts) as i32), (((t + 1) % num_experts) as i32)])
            .collect();
        let topk_w: Vec<f32> = vec![0.5f32; tokens * top_k];

        let act_d = upload(&act);
        let idx_d = upload(&topk_idx);
        let w_d = upload(&topk_w);
        let out32_d = upload(&vec![0u16; tokens * h]);
        let out8_d = upload(&vec![0u16; 8 * h]);

        let fwd = sym::<MoeNvfp4Fwd>(lib, "qwen_moe_nvfp4_forward");
        // tokens = 32 exercises Tensor-Core prefill kernels (moe_nvfp4_tc_fc1/fc2).
        err(lib, unsafe {
            fwd(
                ptr(&act_d),
                ptr(&w13_fp4_d), ptr(&w13_bs_d), ptr(&w13_gs_d),
                ptr(&w2_fp4_d), ptr(&w2_bs_d), ptr(&w2_gs_d),
                ptr(&idx_d), ptr(&w_d), mptr(&out32_d),
                tokens as i32, h as i32, inter as i32, num_experts as i32, top_k as i32,
                0, 0, NULL, 0, NULL,
            )
        });
        // tokens = 8 exercises the reference direct decode kernels on the first 8 rows.
        err(lib, unsafe {
            fwd(
                ptr(&act_d),
                ptr(&w13_fp4_d), ptr(&w13_bs_d), ptr(&w13_gs_d),
                ptr(&w2_fp4_d), ptr(&w2_bs_d), ptr(&w2_gs_d),
                ptr(&idx_d), ptr(&w_d), mptr(&out8_d),
                8, h as i32, inter as i32, num_experts as i32, top_k as i32,
                0, 0, NULL, 0, NULL,
            )
        });

        let got32 = download::<u16>(tokens * h, &out32_d);
        let got8 = download::<u16>(8 * h, &out8_d);
        assert!(got8.iter().any(|&v| fb(v).abs() > 1e-2), "reference decode rows must be non-trivial");
        let mut max_rel = 0.0f32;
        for i in 0..8 * h {
            let denom = fb(got8[i]).abs().max(1.0);
            max_rel = max_rel.max((fb(got32[i]) - fb(got8[i])).abs() / denom);
        }
        assert!(max_rel <= 2e-2, "nvfp4_moe_prefill_tc max_rel={max_rel}");
        assert!(got32[8 * h..].iter().any(|&v| fb(v).abs() > 1e-2), "rows 8..32 should be non-zero");
        assert!(got32.iter().all(|&v| fb(v).is_finite()), "all outputs must be finite");
    }

    #[test]
    fn hc_mix_prefill_tc_matches_decode_reference() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_ops";
        init(lib);
        type HcMixDec = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16,
            *mut u16, *mut f32, i32, i32, i32, i32, Stream,
        ) -> i32;
        type HcPrefillAct = unsafe extern "C" fn(*mut u16, i64, *mut f32, i64, Stream) -> i32;
        type HcPrefillUpRed = unsafe extern "C" fn(
            *const u16, *const u16, *mut u16, i32, i32, i32, Stream,
        ) -> i32;

        let (rows, streams, dim_per_stream, lowrank) = (64usize, 4usize, 2048usize, 256usize);
        let dim = streams * dim_per_stream;

        let h_normed: Vec<u16> = (0..rows * dim)
            .map(|i| bf((((i * 7) % 19) as isize - 9) as f32 * 0.08))
            .collect();
        let w_down: Vec<u16> = (0..lowrank * dim)
            .map(|i| bf((((i * 11) % 23) as isize - 11) as f32 * 0.015))
            .collect();
        let w_up: Vec<u16> = (0..dim * lowrank)
            .map(|i| bf((((i * 13) % 17) as isize - 8) as f32 * 0.03))
            .collect();
        let w_inj: Vec<u16> = (0..streams * dim)
            .map(|i| bf((((i * 5) % 15) as isize - 7) as f32 * 0.02))
            .collect();

        // Reference via existing qwen_hc_mix_decode.
        let hn_d = upload(&h_normed);
        let wd_d = upload(&w_down);
        let wu_d = upload(&w_up);
        let wi_d = upload(&w_inj);
        let ref_x_d = upload(&vec![0u16; rows * dim_per_stream]);
        let ref_inj_d = upload(&vec![0.0f32; rows * streams]);
        err(lib, unsafe {
            sym::<HcMixDec>(lib, "qwen_hc_mix_decode")(
                ptr(&hn_d), ptr(&wd_d), ptr(&wu_d), ptr(&wi_d),
                mptr(&ref_x_d), mptr(&ref_inj_d),
                rows as i32, streams as i32, dim_per_stream as i32, lowrank as i32, NULL,
            )
        });
        let ref_x = download::<u16>(rows * dim_per_stream, &ref_x_d);
        let ref_inj = download::<f32>(rows * streams, &ref_inj_d);

        // Compute linear matmuls (equivalent to linear_nt + cublaslt.gemm_nt_bf16),
        // then run GPU qwen_hc_prefill_act + qwen_hc_prefill_up_reduce.
        let mut hidden_pre = vec![0u16; rows * lowrank];
        for t in 0..rows {
            let h_row = &h_normed[t * dim..(t + 1) * dim];
            for r in 0..lowrank {
                let w_row = &w_down[r * dim..(r + 1) * dim];
                let mut acc = 0.0f32;
                for c in 0..dim {
                    acc += fb(h_row[c]) * fb(w_row[c]);
                }
                hidden_pre[t * lowrank + r] = bf(acc);
            }
        }
        let mut inj_pre = vec![0.0f32; rows * streams];
        for t in 0..rows {
            let h_row = &h_normed[t * dim..(t + 1) * dim];
            for s in 0..streams {
                let w_row = &w_inj[s * dim..(s + 1) * dim];
                let mut acc = 0.0f32;
                for c in 0..dim {
                    acc += fb(h_row[c]) * fb(w_row[c]);
                }
                inj_pre[t * streams + s] = acc;
            }
        }
        let hid_d = upload(&hidden_pre);
        let inj_d = upload(&inj_pre);
        err(lib, unsafe {
            sym::<HcPrefillAct>(lib, "qwen_hc_prefill_act")(
                mptr(&hid_d), (rows * lowrank) as i64,
                mptr(&inj_d), (rows * streams) as i64, NULL,
            )
        });
        let hidden_act = download::<u16>(rows * lowrank, &hid_d);

        let mut up_logits = vec![0u16; rows * dim];
        for t in 0..rows {
            let h_act = &hidden_act[t * lowrank..(t + 1) * lowrank];
            for d in 0..dim {
                let w_row = &w_up[d * lowrank..(d + 1) * lowrank];
                let mut acc = 0.0f32;
                for r in 0..lowrank {
                    acc += fb(h_act[r]) * fb(w_row[r]);
                }
                up_logits[t * dim + d] = bf(acc);
            }
        }
        let up_d = upload(&up_logits);
        let out_x_d = upload(&vec![0u16; rows * dim_per_stream]);
        err(lib, unsafe {
            sym::<HcPrefillUpRed>(lib, "qwen_hc_prefill_up_reduce")(
                ptr(&hn_d), ptr(&up_d), mptr(&out_x_d),
                rows as i32, streams as i32, dim_per_stream as i32, NULL,
            )
        });

        let got_x: Vec<f32> = download::<u16>(rows * dim_per_stream, &out_x_d).into_iter().map(fb).collect();
        let ref_x_f32: Vec<f32> = ref_x.into_iter().map(fb).collect();
        let got_inj = download::<f32>(rows * streams, &inj_d);
        maxerr(&got_x, &ref_x_f32, 2e-2);
        maxerr(&got_inj, &ref_inj, 2e-2);
    }

    #[test]
    fn hc_mix_decode_small_batch_splitk_matches_reference() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_ops";
        init(lib);
        type HcMixDec = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16,
            *mut u16, *mut f32, i32, i32, i32, i32, Stream,
        ) -> i32;
        let hc_mix = sym::<HcMixDec>(lib, "qwen_hc_mix_decode");
        let streams = 4usize;
        let dim_per_stream = 2048usize;
        let lowrank = 256usize;
        let dim = streams * dim_per_stream;

        let h_normed: Vec<u16> = (0..4 * dim)
            .map(|i| bf((((i * 7) % 19) as isize - 9) as f32 * 0.08))
            .collect();
        let w_down: Vec<u16> = (0..lowrank * dim)
            .map(|i| bf((((i * 11) % 23) as isize - 11) as f32 * 0.015))
            .collect();
        let w_up: Vec<u16> = (0..dim * lowrank)
            .map(|i| bf((((i * 13) % 17) as isize - 8) as f32 * 0.03))
            .collect();
        let w_inj: Vec<u16> = (0..streams * dim)
            .map(|i| bf((((i * 5) % 15) as isize - 7) as f32 * 0.02))
            .collect();
        let hn_d = upload(&h_normed);
        let wd_d = upload(&w_down);
        let wu_d = upload(&w_up);
        let wi_d = upload(&w_inj);

        for (rows, with_inj) in [(1usize, true), (2usize, false), (3usize, true), (4usize, true)] {
            let out_x_d = upload(&vec![0u16; rows * dim_per_stream]);
            let out_inj_d = upload(&vec![0.0f32; rows * streams]);
            err(lib, unsafe {
                hc_mix(
                    ptr(&hn_d), ptr(&wd_d), ptr(&wu_d),
                    if with_inj { ptr(&wi_d) } else { std::ptr::null() },
                    mptr(&out_x_d),
                    if with_inj { mptr(&out_inj_d) } else { std::ptr::null_mut() },
                    rows as i32, streams as i32, dim_per_stream as i32, lowrank as i32, NULL,
                )
            });
            let got_x: Vec<f32> = download::<u16>(rows * dim_per_stream, &out_x_d)
                .into_iter().map(fb).collect();
            let got_inj: Vec<f32> = if with_inj {
                download::<f32>(rows * streams, &out_inj_d)
            } else {
                Vec::new()
            };

            let mut ref_x = vec![0.0f32; rows * dim_per_stream];
            let mut ref_inj = vec![0.0f32; rows * streams];
            for t in 0..rows {
                let h_row = &h_normed[t * dim..(t + 1) * dim];
                let mut hidden = vec![0.0f32; lowrank];
                for r in 0..lowrank {
                    let w_row = &w_down[r * dim..(r + 1) * dim];
                    let mut acc = 0.0f32;
                    for c in 0..dim {
                        acc += fb(h_row[c]) * fb(w_row[c]);
                    }
                    hidden[r] = silu(acc * 0.25);
                }
                if with_inj {
                    for s in 0..streams {
                        let w_row = &w_inj[s * dim..(s + 1) * dim];
                        let mut acc = 0.0f32;
                        for c in 0..dim {
                            acc += fb(h_row[c]) * fb(w_row[c]);
                        }
                        ref_inj[t * streams + s] = 2.0 * sigmoid(acc * 0.25);
                    }
                }
                for d in 0..dim_per_stream {
                    let mut acc = 0.0f32;
                    for s in 0..streams {
                        let w_row = &w_up[(s * dim_per_stream + d) * lowrank
                            ..(s * dim_per_stream + d + 1) * lowrank];
                        let mut logit = 0.0f32;
                        for r in 0..lowrank {
                            logit += hidden[r] * fb(w_row[r]);
                        }
                        acc += sigmoid(logit) * fb(h_row[s * dim_per_stream + d]);
                    }
                    ref_x[t * dim_per_stream + d] = acc * 0.25;
                }
            }
            maxerr(&got_x, &ref_x, 1e-2);
            if with_inj {
                maxerr(&got_inj, &ref_inj, 1e-3);
            }
        }
    }

    #[test]
    fn ple_dequant_nf4_interleaved_and_gpu_gather_bit_exact() {
        if !enabled() {
            return;
        }
        use dragha_engine::dtype::{
            decode_nf4_interleaved_row_into, encode_nf4_interleaved_row_into, f32_to_bf16,
            f32_to_f16, nf4_interleaved_row_bytes, NF4_CODEBOOK,
        };
        let lib = "dragha_engine_ops";
        init(lib);
        type PleDequantNf4Interleaved = unsafe extern "C" fn(
            *const u8,
            *const u16,
            *const f32,
            *mut u16,
            i32,
            i32,
            Stream,
        ) -> i32;
        type GatherRowsBf16 =
            unsafe extern "C" fn(*const u16, *const i64, *mut u16, i32, i32, i32, Stream) -> i32;

        let custom_cb: [f32; 16] = [
            -1.0, -0.78, -0.58, -0.41, -0.27, -0.16, -0.06, 0.0, 0.06, 0.16, 0.27, 0.41, 0.58,
            0.78, 0.91, 1.0,
        ];
        for (cols, rows, cb_opt) in [
            (128usize, 32usize, None),
            (128usize, 64usize, Some(NF4_CODEBOOK)),
            (128usize, 16usize, Some(custom_cb)),
            (8usize, 16usize, Some(NF4_CODEBOOK)),
        ] {
            let cb = cb_opt.unwrap_or(NF4_CODEBOOK);
            let row_bytes = nf4_interleaved_row_bytes(cols);
            let ch_u16: Vec<u16> = (0..cols)
                .map(|c| f32_to_f16(0.2 + 0.03 * ((c % 11) as f32)))
                .collect();
            let ch_le: Vec<u8> = ch_u16.iter().flat_map(|v| v.to_le_bytes()).collect();

            let mut table = vec![0u8; rows * row_bytes];
            let mut expected_bf16 = vec![0u16; rows * cols];
            for r in 0..rows {
                let src: Vec<f32> = (0..cols)
                    .map(|c| {
                        if r == 3 && c < 32 {
                            0.0
                        } else {
                            (((r * 31 + c * 7) as f32) * 0.13).sin() * 0.8
                        }
                    })
                    .collect();
                encode_nf4_interleaved_row_into(
                    &src,
                    &ch_le,
                    &cb,
                    &mut table[r * row_bytes..(r + 1) * row_bytes],
                )
                .unwrap();
                let mut dec = vec![0.0f32; cols];
                decode_nf4_interleaved_row_into(
                    &table[r * row_bytes..(r + 1) * row_bytes],
                    &ch_le,
                    &cb,
                    &mut dec,
                )
                .unwrap();
                for c in 0..cols {
                    expected_bf16[r * cols + c] = f32_to_bf16(dec[c]);
                }
            }

            let table_d = upload(&table);
            let ch_d = upload(&ch_u16);
            let cb_d = cb_opt.map(|arr| upload(&arr));
            let out_d = upload(&vec![0u16; rows * cols]);
            err(lib, unsafe {
                sym::<PleDequantNf4Interleaved>(lib, "qwen_ple_dequant_nf4_interleaved")(
                    ptr(&table_d),
                    ptr(&ch_d),
                    cb_d.as_ref().map_or(std::ptr::null(), |b| ptr(b)),
                    mptr(&out_d),
                    rows as i32,
                    cols as i32,
                    NULL,
                )
            });
            let got = download::<u16>(rows * cols, &out_d);
            assert_eq!(
                got, expected_bf16,
                "ple_dequant_nf4_interleaved bit mismatch cols={cols} rows={rows} custom={}",
                cb_opt.is_some()
            );

            let indices: Vec<i64> = (0..8).map(|i| ((i * 5 + 3) % rows) as i64).collect();
            let idx_d = upload(&indices);
            let staged_d = upload(&vec![0u8; indices.len() * row_bytes]);
            err(lib, unsafe {
                sym::<GatherRowsBf16>(lib, "qwen_gather_rows_bf16")(
                    ptr(&table_d) as *const u16,
                    ptr(&idx_d),
                    mptr(&staged_d) as *mut u16,
                    indices.len() as i32,
                    (row_bytes / 2) as i32,
                    rows as i32,
                    NULL,
                )
            });
            let gathered_bf16_d = upload(&vec![0u16; indices.len() * cols]);
            err(lib, unsafe {
                sym::<PleDequantNf4Interleaved>(lib, "qwen_ple_dequant_nf4_interleaved")(
                    ptr(&staged_d),
                    ptr(&ch_d),
                    cb_d.as_ref().map_or(std::ptr::null(), |b| ptr(b)),
                    mptr(&gathered_bf16_d),
                    indices.len() as i32,
                    cols as i32,
                    NULL,
                )
            });
            let got_gathered = download::<u16>(indices.len() * cols, &gathered_bf16_d);
            for (pos, &src_row) in indices.iter().enumerate() {
                let sr = src_row as usize;
                assert_eq!(
                    &got_gathered[pos * cols..(pos + 1) * cols],
                    &expected_bf16[sr * cols..(sr + 1) * cols],
                    "GPU gather + NF4 dequant mismatch at pos={pos} src_row={sr}"
                );
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod cuda_unmodified_perf_tests {
    use dragha_engine::device::cuda::ffi::cached_library;
    use dragha_engine::device::cuda::CudaBuffer;
    use std::os::raw::{c_char, c_void};

    type Stream = *mut c_void;
    type LastError = unsafe extern "C" fn() -> *const c_char;
    const NULL: *mut c_void = std::ptr::null_mut();

    fn enabled() -> bool {
        std::env::var_os("DRAGHAENGINE_CUDA_SHIM_DIR").is_some()
            && dragha_engine::device::cuda::ffi::cuda_available()
    }
    fn c_prefix(name: &str) -> String {
        name.strip_prefix("dragha_engine_")
            .map(|rest| format!("qwen_{rest}"))
            .unwrap_or_else(|| name.to_string())
    }
    fn sym<T: Copy>(name: &str, symbol: &str) -> T {
        unsafe {
            cached_library(name, &[format!("lib{name}.so").as_str()])
                .expect("library")
                .symbol(symbol)
                .expect("symbol")
        }
    }
    fn init(name: &str) {
        let f = sym::<unsafe extern "C" fn(i32) -> i32>(name, &format!("{}_init", c_prefix(name)));
        let status = unsafe { f(0) };
        if status != 0 {
            err(name, status);
        }
    }
    fn err(lib: &str, status: i32) {
        if status != 0 {
            let f = sym::<LastError>(lib, &format!("{}_last_error", c_prefix(lib)));
            let p = unsafe { f() };
            panic!(
                "{lib}: status {status}: {}",
                if p.is_null() {
                    "null".into()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(p).to_string_lossy() }
                }
            );
        }
    }
    fn ptr<T>(b: &CudaBuffer) -> *const T {
        b.ptr as usize as *const T
    }
    fn mptr<T>(b: &CudaBuffer) -> *mut T {
        b.ptr as usize as *mut T
    }
    fn upload<T: Copy>(v: &[T]) -> CudaBuffer {
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
        };
        CudaBuffer::from_host_bytes(bytes).expect("H2D")
    }
    fn download<T: Copy>(n: usize, b: &CudaBuffer) -> Vec<T> {
        let bytes = b.to_host_bytes().expect("D2H");
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), n) }.to_vec()
    }
    fn bf(x: f32) -> u16 {
        let u = x.to_bits();
        ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
    }
    fn fb(x: u16) -> f32 {
        f32::from_bits((x as u32) << 16)
    }
    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }
    fn silu(x: f32) -> f32 {
        x * sigmoid(x)
    }
    fn maxerr(a: &[f32], b: &[f32], tol: f32) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "idx {i}: {x} vs {y}, max tol {tol}"
            );
        }
    }

    #[test]
    fn lm_head_bf16_argmax_matches_reference() {
        if !enabled() {
            return;
        }
        let ops = "dragha_engine_ops";
        init(ops);
        type Bf16Argmax = unsafe extern "C" fn(
            *const u16,
            *const u16,
            *mut i32,
            i32,
            i32,
            i32,
            *mut c_void,
            usize,
            Stream,
        ) -> i32;
        let run = sym::<Bf16Argmax>(ops, "qwen_lm_head_bf16_argmax");

        for &(m, vocab, hidden) in &[
            (1usize, 4096usize, 2048usize),
            (4, 4096, 2048),
            (16, 4096, 2048),
            (3, 130, 135),
        ] {
            let x: Vec<u16> = (0..m * hidden)
                .map(|i| bf((((i * 7 + 3) % 23) as isize - 11) as f32 * 0.05))
                .collect();
            let w: Vec<u16> = (0..vocab * hidden)
                .map(|i| bf((((i * 11 + 5) % 29) as isize - 14) as f32 * 0.04))
                .collect();
            let xd = upload(&x);
            let wd = upload(&w);
            let out_d = upload(&vec![-1i32; m]);
            err(ops, unsafe {
                run(
                    ptr(&xd),
                    ptr(&wd),
                    mptr(&out_d),
                    m as i32,
                    vocab as i32,
                    hidden as i32,
                    NULL,
                    0,
                    NULL,
                )
            });
            let got = download::<i32>(m, &out_d);
            for row in 0..m {
                let mut best_val = f32::NEG_INFINITY;
                let mut best_idx = 0i32;
                for v in 0..vocab {
                    let mut acc = 0.0f32;
                    for k in 0..hidden {
                        acc += fb(x[row * hidden + k]) * fb(w[v * hidden + k]);
                    }
                    if v == 0 || acc > best_val || (acc == best_val && (v as i32) < best_idx) {
                        best_val = acc;
                        best_idx = v as i32;
                    }
                }
                assert_eq!(
                    got[row], best_idx,
                    "lm_head_bf16_argmax mismatch for m={m} vocab={vocab} hidden={hidden} row={row}"
                );
            }
        }
    }

    #[test]
    fn shared_expert_bf16_splitk_matches_reference() {
        if !enabled() {
            return;
        }
        let gemm = "dragha_engine_gemm_moe";
        init(gemm);
        type SharedFwd = unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *mut u16,
            i32,
            i32,
            i32,
            i32,
            Stream,
            Stream,
        ) -> i32;
        let run = sym::<SharedFwd>(gemm, "qwen_moe_shared_expert_forward");
        let (hidden, inter) = (2048usize, 512usize);

        let gate_up: Vec<u16> = (0..2 * inter * hidden)
            .map(|i| bf((((i * 5 + 1) % 19) as isize - 9) as f32 * 0.03))
            .collect();
        let down: Vec<u16> = (0..hidden * inter)
            .map(|i| bf((((i * 7 + 3) % 17) as isize - 8) as f32 * 0.03))
            .collect();
        let sgate: Vec<u16> = (0..hidden)
            .map(|i| bf((((i * 3 + 2) % 13) as isize - 6) as f32 * 0.04))
            .collect();

        let gu_d = upload(&gate_up);
        let dn_d = upload(&down);
        let sg_d = upload(&sgate);

        for &tokens in &[1usize, 2, 4, 8] {
            for &add_to_output in &[0i32, 1i32] {
                let x: Vec<u16> = (0..tokens * hidden)
                    .map(|i| bf((((i * 9 + 4) % 21) as isize - 10) as f32 * 0.05))
                    .collect();
                let init_out: Vec<u16> = (0..tokens * hidden)
                    .map(|i| bf(((i % 11) as isize - 5) as f32 * 0.1))
                    .collect();
                let xd = upload(&x);
                let out_d = upload(&init_out);
                err(gemm, unsafe {
                    run(
                        ptr(&xd),
                        ptr(&gu_d),
                        ptr(&dn_d),
                        ptr(&sg_d),
                        mptr(&out_d),
                        tokens as i32,
                        hidden as i32,
                        inter as i32,
                        add_to_output,
                        NULL,
                        NULL,
                    )
                });
                let got: Vec<f32> = download::<u16>(tokens * hidden, &out_d)
                    .into_iter()
                    .map(fb)
                    .collect();
                let mut expected = vec![0.0f32; tokens * hidden];
                for m in 0..tokens {
                    let mut sg_dot = 0.0f32;
                    for k in 0..hidden {
                        sg_dot += fb(x[m * hidden + k]) * fb(sgate[k]);
                    }
                    let sg_scale = sigmoid(sg_dot);
                    let mut mid = vec![0.0f32; inter];
                    for col in 0..inter {
                        let mut g = 0.0f32;
                        let mut u = 0.0f32;
                        for k in 0..hidden {
                            let xv = fb(x[m * hidden + k]);
                            g += xv * fb(gate_up[col * hidden + k]);
                            u += xv * fb(gate_up[(inter + col) * hidden + k]);
                        }
                        mid[col] = fb(bf(silu(g) * u));
                    }
                    for row in 0..hidden {
                        let mut acc = 0.0f32;
                        for k in 0..inter {
                            acc += mid[k] * fb(down[row * inter + k]);
                        }
                        let base = if add_to_output != 0 {
                            fb(init_out[m * hidden + row])
                        } else {
                            0.0
                        };
                        expected[m * hidden + row] = fb(bf(base + acc * sg_scale));
                    }
                }
                maxerr(&got, &expected, 6e-2);
            }
        }
    }

    #[test]
    fn gemm_bf16_decode_nt_matches_reference() {
        if !enabled() {
            return;
        }
        let gemm = "dragha_engine_gemm_moe";
        init(gemm);
        type GemmBf16DecodeNtFn = unsafe extern "C" fn(
            *const u16,
            *const u16,
            *mut std::ffi::c_void,
            i32,
            i32,
            i32,
            i32,
            Stream,
        ) -> i32;
        let f = sym::<GemmBf16DecodeNtFn>(gemm, "qwen_gemm_bf16_decode_nt");
        for &(m, n, k, out_is_fp32) in &[
            (1usize, 64usize, 2048usize, 0i32),
            (4, 64, 2048, 1),
            (1, 2048, 2048, 0),
            (3, 512, 2048, 1),
            (4, 256, 2048, 0),
        ] {
            let x: Vec<u16> = (0..m * k)
                .map(|i| bf((((i * 37 + 11) % 29) as f32 - 14.0) * 0.03125))
                .collect();
            let w: Vec<u16> = (0..n * k)
                .map(|i| bf((((i * 53 + 7) % 31) as f32 - 15.0) * 0.025))
                .collect();
            let x_d = upload(&x);
            let w_d = upload(&w);
            let out_bytes = m * n * if out_is_fp32 != 0 { 4 } else { 2 };
            let out_d = CudaBuffer::alloc_bytes(out_bytes).unwrap();
            err(gemm, unsafe {
                f(
                    ptr(&x_d),
                    ptr(&w_d),
                    out_d.ptr as *mut std::ffi::c_void,
                    m as i32,
                    n as i32,
                    k as i32,
                    out_is_fp32,
                    NULL,
                )
            });
            let got: Vec<f32> = if out_is_fp32 != 0 {
                download::<f32>(m * n, &out_d)
            } else {
                download::<u16>(m * n, &out_d).into_iter().map(fb).collect()
            };
            let mut expected = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for j in 0..k {
                        acc += fb(x[r * k + j]) * fb(w[c * k + j]);
                    }
                    expected[r * n + c] = if out_is_fp32 != 0 { acc } else { fb(bf(acc)) };
                }
            }
            maxerr(&got, &expected, if out_is_fp32 != 0 { 2e-2 } else { 5e-2 });
        }
    }

    #[test]
    fn sample_top_k_top_p_matches_reference() {
        if !enabled() {
            return;
        }
        let ops_lib = "dragha_engine_ops";
        init(ops_lib);
        type SampleFn = unsafe extern "C" fn(
            *const f32,
            *const f32,
            *const f32,
            *const i32,
            *const i32,
            *const f32,
            *mut i32,
            *mut i32,
            i32,
            i32,
            Stream,
        ) -> i32;
        let run = sym::<SampleFn>(ops_lib, "qwen_sample_top_k_top_p");

        let vocab = 16384usize;
        let rows = 4usize;
        let mut logits = vec![-10.0f32; rows * vocab];
        // Row 0: greedy with EOS suppression (peak at 42 suppressed -> picks 100)
        logits[0 * vocab + 42] = 9.0;
        logits[0 * vocab + 100] = 7.5;
        logits[0 * vocab + 200] = 6.0;
        // Row 1: top_k=3, top_p=0.95, T=1.0, uniform selects 2nd highest (id 501)
        logits[1 * vocab + 500] = 8.0;
        logits[1 * vocab + 501] = 8.0; // tie -> id 500 before 501
        logits[1 * vocab + 502] = 7.0;
        logits[1 * vocab + 503] = 6.9;
        // Row 2: pure top_p=0.8 (top_k=-1), T=0.5, sharp peak at 9000
        logits[2 * vocab + 9000] = 12.0;
        logits[2 * vocab + 9001] = 11.0;
        logits[2 * vocab + 9002] = 5.0;
        // Row 3: top_k=20, top_p=0.95, T=1.0, uniform=0.0 -> picks top-1 (id 12345)
        for j in 0..25 {
            logits[3 * vocab + 12345 + j] = 10.0 - j as f32 * 0.25;
        }

        let temps = vec![0.0f32, 1.0, 0.5, 1.0];
        let top_ps = vec![1.0f32, 0.95, 0.8, 0.95];
        let top_ks = vec![-1i32, 3, -1, 20];
        let suppress_eos = vec![42i32, -1, -1, -1];
        let uniforms = vec![0.5f32, 0.55, 0.1, 0.0];

        let l_d = upload(&logits);
        let t_d = upload(&temps);
        let p_d = upload(&top_ps);
        let k_d = upload(&top_ks);
        let e_d = upload(&suppress_eos);
        let u_d = upload(&uniforms);
        let out_d = CudaBuffer::alloc_bytes(rows * 4).unwrap();
        let ovf_d = CudaBuffer::alloc_bytes(4).unwrap();

        err(ops_lib, unsafe {
            run(
                ptr(&l_d),
                ptr(&t_d),
                ptr(&p_d),
                ptr(&k_d),
                ptr(&e_d),
                ptr(&u_d),
                mptr(&out_d),
                mptr(&ovf_d),
                rows as i32,
                vocab as i32,
                NULL,
            )
        });
        let got = download::<i32>(rows, &out_d);
        let ovf = download::<i32>(1, &ovf_d);
        assert_eq!(ovf[0], 0, "unexpected overflow");
        assert_eq!(got[0], 100, "row 0 EOS suppression + greedy failed");
        assert_eq!(got[1], 501, "row 1 top_k=3 uniform=0.55 should pick 2nd tie (501)");
        assert_eq!(got[2], 9000, "row 2 pure top_p sharp peak failed");
        assert_eq!(got[3], 12345, "row 3 top_k=20 uniform=0.0 should pick top-1");
    }

    fn ref_top_k_top_p_dist(
        logits: &[f32],
        temp: f32,
        top_p: f32,
        top_k: i32,
        eos_id: i32,
    ) -> (i32, Vec<(i32, f32)>) {
        let mut pairs: Vec<(i32, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                let id = i as i32;
                if id == eos_id || !v.is_finite() {
                    None
                } else {
                    Some((id, v))
                }
            })
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if pairs.is_empty() {
            return (0, Vec::new());
        }
        let best_id = pairs[0].0;
        if temp <= 1e-6 || top_k == 1 {
            return (best_id, Vec::new());
        }
        let inv_t = 1.0f32 / temp;
        let top0 = pairs[0].1;
        let full_sum: f32 = pairs.iter().map(|&(_, v)| ((v - top0) * inv_t).exp()).sum();
        let use_topk = top_k > 0;
        if use_topk && pairs.len() > top_k as usize {
            pairs.truncate(top_k as usize);
        }
        let exps: Vec<f32> = pairs.iter().map(|&(_, v)| ((v - top0) * inv_t).exp()).collect();
        let topk_sum: f32 = exps.iter().sum();
        let norm_denom = if use_topk { topk_sum } else { full_sum };
        let tp = top_p.clamp(1e-7, 1.0);
        let mut keep = 1usize;
        let mut kept_mass = exps[0];
        let mut cum = if norm_denom > 0.0 {
            exps[0] / norm_denom
        } else {
            1.0
        };
        for i in 1..pairs.len() {
            if cum >= tp {
                break;
            }
            kept_mass += exps[i];
            cum += if norm_denom > 0.0 {
                exps[i] / norm_denom
            } else {
                0.0
            };
            keep = i + 1;
        }
        let dist = (0..keep)
            .map(|i| (pairs[i].0, exps[i] / kept_mass))
            .collect();
        (best_id, dist)
    }

    #[test]
    fn mtp_hc_inject_null_matches_unit_broadcast_reference() {
        if !enabled() {
            return;
        }
        let ops_lib = "dragha_engine_ops";
        init(ops_lib);
        type HcInjectFn = unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const f32,
            *const u16,
            *mut u16,
            *mut u16,
            i32,
            i32,
            i32,
            i32,
            f32,
            Stream,
        ) -> i32;
        let run = sym::<HcInjectFn>(ops_lib, "qwen_hc_inject_and_norm");
        let eps = 1e-6f32;

        // Covers reg decode (rows=3, width=2048), prefill opt (rows=200, width=2048),
        // and general unaligned fallback (rows=2, width=130).
        for &(rows, streams, width, group_size) in &[
            (3usize, 4usize, 2048usize, 2048usize),
            (200, 4, 2048, 2048),
            (2, 4, 130, 130),
        ] {
            let h: Vec<u16> = (0..rows * streams * width)
                .map(|i| bf((((i * 13 + 5) % 29) as isize - 14) as f32 * 0.06))
                .collect();
            let block_out: Vec<u16> = (0..rows * width)
                .map(|i| bf((((i * 7 + 3) % 23) as isize - 11) as f32 * 0.05))
                .collect();
            let norm_w: Vec<u16> = (0..streams * width)
                .map(|i| bf((((i * 11 + 1) % 19) as isize - 9) as f32 * 0.04))
                .collect();
            let ones_inj = vec![1.0f32; rows * streams];

            let h_d = upload(&h);
            let bo_d = upload(&block_out);
            let nw_d = upload(&norm_w);
            let ones_d = upload(&ones_inj);

            let hout_null_d = CudaBuffer::alloc_bytes(rows * streams * width * 2).unwrap();
            let hnorm_null_d = CudaBuffer::alloc_bytes(rows * streams * width * 2).unwrap();
            let hout_one_d = CudaBuffer::alloc_bytes(rows * streams * width * 2).unwrap();
            let hnorm_one_d = CudaBuffer::alloc_bytes(rows * streams * width * 2).unwrap();

            err(ops_lib, unsafe {
                run(
                    ptr(&h_d),
                    ptr(&bo_d),
                    std::ptr::null(),
                    ptr(&nw_d),
                    mptr(&hout_null_d),
                    mptr(&hnorm_null_d),
                    rows as i32,
                    streams as i32,
                    width as i32,
                    group_size as i32,
                    eps,
                    NULL,
                )
            });
            err(ops_lib, unsafe {
                run(
                    ptr(&h_d),
                    ptr(&bo_d),
                    ptr(&ones_d),
                    ptr(&nw_d),
                    mptr(&hout_one_d),
                    mptr(&hnorm_one_d),
                    rows as i32,
                    streams as i32,
                    width as i32,
                    group_size as i32,
                    eps,
                    NULL,
                )
            });

            let hout_null = download::<u16>(rows * streams * width, &hout_null_d);
            let hnorm_null = download::<u16>(rows * streams * width, &hnorm_null_d);
            let hout_one = download::<u16>(rows * streams * width, &hout_one_d);
            let hnorm_one = download::<u16>(rows * streams * width, &hnorm_one_d);
            assert_eq!(hout_null, hout_one, "h_out mismatch for rows={rows} width={width}");
            assert_eq!(hnorm_null, hnorm_one, "h_normed mismatch for rows={rows} width={width}");

            // Check against FP32 reference on the first 4 rows.
            let check_rows = rows.min(4);
            let mut ref_hout = vec![0.0f32; check_rows * streams * width];
            let mut ref_hnorm = vec![0.0f32; check_rows * streams * width];
            for r in 0..check_rows {
                for s in 0..streams {
                    let h_off = (r * streams + s) * width;
                    let mut ss = 0.0f32;
                    for c in 0..width {
                        let v = fb(bf(fb(h[h_off + c]) + fb(block_out[r * width + c])));
                        ref_hout[h_off + c] = v;
                        ss += v * v;
                    }
                    let rstd = (ss / width as f32 + eps).sqrt().recip();
                    for c in 0..width {
                        let wv = 1.0f32 + fb(norm_w[s * width + c]);
                        ref_hnorm[h_off + c] = fb(bf((ref_hout[h_off + c] * rstd) * wv));
                    }
                }
            }
            let got_hout: Vec<f32> = hout_null[..check_rows * streams * width]
                .iter()
                .copied()
                .map(fb)
                .collect();
            let got_hnorm: Vec<f32> = hnorm_null[..check_rows * streams * width]
                .iter()
                .copied()
                .map(fb)
                .collect();
            maxerr(&got_hout, &ref_hout, 1e-5);
            maxerr(&got_hnorm, &ref_hnorm, 2e-2);
        }
    }

    #[test]
    fn mtp_pre_fc_norms_split_bf16_matches_fp32_reference_and_inplace() {
        if !enabled() {
            return;
        }
        let ops_lib = "dragha_engine_ops";
        init(ops_lib);
        type SplitNormFn = unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *mut u16,
            *mut u16,
            i32,
            i32,
            i32,
            f32,
            Stream,
        ) -> i32;
        let run = sym::<SplitNormFn>(ops_lib, "qwen_mtp_pre_fc_norms_split_bf16");
        let eps = 1e-6f32;

        // Exact Qwen4 dims (2048 + single-8192) across B=1,4,16,64 + ragged fallback.
        for &(rows, emb_dim, hc_dim) in &[
            (1usize, 2048usize, 8192usize),
            (4, 2048, 8192),
            (16, 2048, 8192),
            (64, 2048, 8192),
            (3, 130, 518),
        ] {
            let e_in: Vec<u16> = (0..rows * emb_dim)
                .map(|i| bf((((i * 7 + 3) % 25) as isize - 12) as f32 * 0.08))
                .collect();
            // Deliberately give the 4 HC quarters very different scales (0.1x, 1x, 3x, 8x)
            // so a buggy per-2048 grouped RMS would diverge massively from single-8192 RMS.
            let h_in: Vec<u16> = (0..rows * hc_dim)
                .map(|i| {
                    let c = i % hc_dim;
                    let q = (c * 4) / hc_dim;
                    let scale = [0.05f32, 0.25, 0.9, 2.4][q.min(3)];
                    bf((((i * 11 + 5) % 21) as isize - 10) as f32 * scale)
                })
                .collect();
            let w_emb: Vec<u16> = (0..emb_dim)
                .map(|i| bf((((i * 5 + 1) % 17) as isize - 8) as f32 * 0.05))
                .collect();
            let w_hid: Vec<u16> = (0..hc_dim)
                .map(|i| bf((((i * 13 + 2) % 19) as isize - 9) as f32 * 0.05))
                .collect();

            let e_d = upload(&e_in);
            let h_d = upload(&h_in);
            let we_d = upload(&w_emb);
            let wh_d = upload(&w_hid);
            let eo_d = CudaBuffer::alloc_bytes(rows * emb_dim * 2).unwrap();
            let ho_d = CudaBuffer::alloc_bytes(rows * hc_dim * 2).unwrap();

            err(ops_lib, unsafe {
                run(
                    ptr(&e_d),
                    ptr(&h_d),
                    ptr(&we_d),
                    ptr(&wh_d),
                    mptr(&eo_d),
                    mptr(&ho_d),
                    rows as i32,
                    emb_dim as i32,
                    hc_dim as i32,
                    eps,
                    NULL,
                )
            });
            let got_e_u16 = download::<u16>(rows * emb_dim, &eo_d);
            let got_h_u16 = download::<u16>(rows * hc_dim, &ho_d);

            // Verify in-place aliasing produces bit-identical output.
            let e_ip_d = upload(&e_in);
            let h_ip_d = upload(&h_in);
            err(ops_lib, unsafe {
                run(
                    ptr(&e_ip_d),
                    ptr(&h_ip_d),
                    ptr(&we_d),
                    ptr(&wh_d),
                    mptr(&e_ip_d),
                    mptr(&h_ip_d),
                    rows as i32,
                    emb_dim as i32,
                    hc_dim as i32,
                    eps,
                    NULL,
                )
            });
            assert_eq!(download::<u16>(rows * emb_dim, &e_ip_d), got_e_u16);
            assert_eq!(download::<u16>(rows * hc_dim, &h_ip_d), got_h_u16);

            let mut ref_e = vec![0.0f32; rows * emb_dim];
            let mut ref_h = vec![0.0f32; rows * hc_dim];
            for r in 0..rows {
                let mut sse = 0.0f32;
                for c in 0..emb_dim {
                    let x = fb(e_in[r * emb_dim + c]);
                    sse += x * x;
                }
                let rstd_e = (sse / emb_dim as f32 + eps).sqrt().recip();
                for c in 0..emb_dim {
                    let x = fb(e_in[r * emb_dim + c]);
                    ref_e[r * emb_dim + c] = fb(bf((x * rstd_e) * (1.0f32 + fb(w_emb[c]))));
                }

                let mut ssh = 0.0f32;
                for c in 0..hc_dim {
                    let x = fb(h_in[r * hc_dim + c]);
                    ssh += x * x;
                }
                let rstd_h = (ssh / hc_dim as f32 + eps).sqrt().recip();
                for c in 0..hc_dim {
                    let x = fb(h_in[r * hc_dim + c]);
                    ref_h[r * hc_dim + c] = fb(bf((x * rstd_h) * (1.0f32 + fb(w_hid[c]))));
                }
            }
            let got_e: Vec<f32> = got_e_u16.into_iter().map(fb).collect();
            let got_h: Vec<f32> = got_h_u16.into_iter().map(fb).collect();
            maxerr(&got_e, &ref_e, 2e-2);
            maxerr(&got_h, &ref_h, 2e-2);
        }
    }

    #[test]
    fn mtp_expand_rows_i32_vec_and_scalar() {
        if !enabled() {
            return;
        }
        let ops_lib = "dragha_engine_ops";
        init(ops_lib);
        type ExpandFn = unsafe extern "C" fn(*const i32, *mut i32, i32, i32, i32, Stream) -> i32;
        let run = sym::<ExpandFn>(ops_lib, "qwen_expand_rows_i32");

        for &(batch, repeat, cols) in &[(5usize, 3usize, 64usize), (4, 3, 13), (64, 3, 128)] {
            let src: Vec<i32> = (0..batch * cols).map(|i| (i as i32) * 3 - 7).collect();
            let src_d = upload(&src);
            let dst_d = CudaBuffer::alloc_bytes(batch * repeat * cols * 4).unwrap();
            err(ops_lib, unsafe {
                run(
                    ptr(&src_d),
                    mptr(&dst_d),
                    batch as i32,
                    repeat as i32,
                    cols as i32,
                    NULL,
                )
            });
            let got = download::<i32>(batch * repeat * cols, &dst_d);
            for b in 0..batch {
                for rep in 0..repeat {
                    let row = b * repeat + rep;
                    assert_eq!(
                        &got[row * cols..(row + 1) * cols],
                        &src[b * cols..(b + 1) * cols],
                        "expand mismatch b={b} rep={rep} cols={cols}"
                    );
                }
            }
        }
    }

    #[test]
    fn mtp_qsa_prep_kv_only_and_indexer_skip_match_full() {
        if !enabled() {
            return;
        }
        let qsa_lib = "dragha_engine_attn_qsa";
        init(qsa_lib);
        type PrepFp8Int8Fn = unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const u16,
            *const f32,
            *const f32,
            *const i32,
            *const i32,
            *const i32,
            *mut u16,
            *mut u16,
            *mut u8,
            *mut u8,
            *mut u16,
            *mut f32,
            *mut i32,
            *mut u16,
            *const i32,
            *mut i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            f32,
            Stream,
        ) -> i32;
        let run = sym::<PrepFp8Int8Fn>(qsa_lib, "qwen_qsa_prep_kv_store_fp8_int8idx");

        let q_heads = 16usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let idx_heads = 4usize;
        let idx_head_dim = 128usize;
        let rotary_dim = 64usize;
        let rope_stride = rotary_dim / 2;
        let compress_ratio = 4usize;
        let fp8_row_bytes = (head_dim + 19) & !15;
        let int8_idx_row_bytes = (idx_head_dim + 4 + 15) & !15;
        let eps = 1e-6f32;

        // Test both tokens <= 16 (head-parallel kernel) and tokens > 16 (block kernel + parallel k_idx).
        for &(seqs, tok_per_seq) in &[(2usize, 3usize), (2usize, 20usize)] {
            let tokens = seqs * tok_per_seq;
            let max_slots = tokens + 8;
            let max_groups = max_slots / compress_ratio + 4;

            let qg: Vec<u16> = (0..tokens * q_heads * 2 * head_dim)
                .map(|i| bf((((i * 5 + 1) % 23) as isize - 11) as f32 * 0.04))
                .collect();
            let k_proj: Vec<u16> = (0..tokens * kv_heads * head_dim)
                .map(|i| bf((((i * 7 + 3) % 29) as isize - 14) as f32 * 0.05))
                .collect();
            let v_proj: Vec<u16> = (0..tokens * kv_heads * head_dim)
                .map(|i| bf((((i * 11 + 2) % 19) as isize - 9) as f32 * 0.06))
                .collect();
            let qk_idx: Vec<u16> = (0..tokens * (idx_heads + 1) * idx_head_dim)
                .map(|i| bf((((i * 13 + 7) % 31) as isize - 15) as f32 * 0.04))
                .collect();
            let q_nw: Vec<u16> = (0..head_dim).map(|i| bf((i % 7) as f32 * 0.02)).collect();
            let k_nw: Vec<u16> = (0..head_dim).map(|i| bf((i % 11) as f32 * 0.02)).collect();
            let qi_nw: Vec<u16> = (0..idx_head_dim).map(|i| bf((i % 5) as f32 * 0.03)).collect();
            let ki_nw: Vec<u16> = (0..idx_head_dim).map(|i| bf((i % 9) as f32 * 0.03)).collect();
            let mut cos = vec![0.0f32; tokens * rope_stride];
            let mut sin = vec![0.0f32; tokens * rope_stride];
            for t in 0..tokens {
                for j in 0..rope_stride {
                    let ang = (t as f32) * (10000.0f32).powf(-2.0 * j as f32 / rotary_dim as f32);
                    cos[t * rope_stride + j] = ang.cos();
                    sin[t * rope_stride + j] = ang.sin();
                }
            }
            let slot_mapping: Vec<i32> = (0..tokens).map(|t| (t + 4) as i32).collect();
            let cu_seqlens: Vec<i32> = (0..=seqs).map(|s| (s * tok_per_seq) as i32).collect();
            let state_indices: Vec<i32> = (0..seqs).map(|s| s as i32).collect();

            let qg_d = upload(&qg);
            let k_d = upload(&k_proj);
            let v_d = upload(&v_proj);
            let qki_d = upload(&qk_idx);
            let qnw_d = upload(&q_nw);
            let knw_d = upload(&k_nw);
            let qinw_d = upload(&qi_nw);
            let kinw_d = upload(&ki_nw);
            let cos_d = upload(&cos);
            let sin_d = upload(&sin);
            let sm_d = upload(&slot_mapping);
            let cu_d = upload(&cu_seqlens);
            let si_d = upload(&state_indices);

            let kv_bytes = max_slots * kv_heads * fp8_row_bytes;
            let idx_k_bytes = max_groups * int8_idx_row_bytes;
            let tail_elems = seqs * (compress_ratio - 1) * 3 * idx_head_dim;

            // 1. Full reference call
            let q_out_d = upload(&vec![0u16; tokens * q_heads * head_dim]);
            let g_out_d = upload(&vec![0u16; tokens * q_heads * head_dim]);
            let qi_out_d = upload(&vec![0u16; tokens * idx_heads * idx_head_dim]);
            let kc_full_d = upload(&vec![0u8; kv_bytes]);
            let vc_full_d = upload(&vec![0u8; kv_bytes]);
            let ts_full_d = upload(&vec![0.0f32; tail_elems]);
            let tl_full_d = upload(&vec![0i32; seqs]);
            let ikc_full_d = upload(&vec![0u8; idx_k_bytes]);
            let oc_full_d = upload(&vec![0i32; seqs * 2]);

            err(qsa_lib, unsafe {
                run(
                    ptr(&qg_d),
                    ptr(&k_d),
                    ptr(&v_d),
                    ptr(&qki_d),
                    ptr(&qnw_d),
                    ptr(&knw_d),
                    ptr(&qinw_d),
                    ptr(&kinw_d),
                    ptr(&cos_d),
                    ptr(&sin_d),
                    ptr(&sm_d),
                    ptr(&cu_d),
                    ptr(&si_d),
                    mptr(&q_out_d),
                    mptr(&g_out_d),
                    mptr(&kc_full_d),
                    mptr(&vc_full_d),
                    mptr(&qi_out_d),
                    mptr(&ts_full_d),
                    mptr(&tl_full_d),
                    mptr::<u16>(&ikc_full_d),
                    std::ptr::null(),
                    mptr(&oc_full_d),
                    seqs as i32,
                    tokens as i32,
                    q_heads as i32,
                    kv_heads as i32,
                    head_dim as i32,
                    idx_heads as i32,
                    idx_head_dim as i32,
                    rotary_dim as i32,
                    rope_stride as i32,
                    compress_ratio as i32,
                    max_groups as i32,
                    0,
                    eps,
                    NULL,
                )
            });

            // 2. KV-only call (qg_proj=null, q_out=null, gate_out=null, q_norm_w=null, q_idx_out=null, q_idx_norm_w=null)
            let kc_kv_d = upload(&vec![0u8; kv_bytes]);
            let vc_kv_d = upload(&vec![0u8; kv_bytes]);
            let ts_kv_d = upload(&vec![0.0f32; tail_elems]);
            let tl_kv_d = upload(&vec![0i32; seqs]);
            let ikc_kv_d = upload(&vec![0u8; idx_k_bytes]);
            let oc_kv_d = upload(&vec![0i32; seqs * 2]);

            err(qsa_lib, unsafe {
                run(
                    std::ptr::null(),
                    ptr(&k_d),
                    ptr(&v_d),
                    ptr(&qki_d),
                    std::ptr::null(),
                    ptr(&knw_d),
                    std::ptr::null(),
                    ptr(&kinw_d),
                    ptr(&cos_d),
                    ptr(&sin_d),
                    ptr(&sm_d),
                    ptr(&cu_d),
                    ptr(&si_d),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    mptr(&kc_kv_d),
                    mptr(&vc_kv_d),
                    std::ptr::null_mut(),
                    mptr(&ts_kv_d),
                    mptr(&tl_kv_d),
                    mptr::<u16>(&ikc_kv_d),
                    std::ptr::null(),
                    mptr(&oc_kv_d),
                    seqs as i32,
                    tokens as i32,
                    0,
                    kv_heads as i32,
                    head_dim as i32,
                    idx_heads as i32,
                    idx_head_dim as i32,
                    rotary_dim as i32,
                    rope_stride as i32,
                    compress_ratio as i32,
                    max_groups as i32,
                    0,
                    eps,
                    NULL,
                )
            });

            assert_eq!(download::<u8>(kv_bytes, &kc_kv_d), download::<u8>(kv_bytes, &kc_full_d));
            assert_eq!(download::<u8>(kv_bytes, &vc_kv_d), download::<u8>(kv_bytes, &vc_full_d));
            assert_eq!(download::<u8>(idx_k_bytes, &ikc_kv_d), download::<u8>(idx_k_bytes, &ikc_full_d));
            assert_eq!(download::<f32>(tail_elems, &ts_kv_d), download::<f32>(tail_elems, &ts_full_d));
            assert_eq!(download::<i32>(seqs, &tl_kv_d), download::<i32>(seqs, &tl_full_d));
            assert_eq!(download::<i32>(seqs * 2, &oc_kv_d), download::<i32>(seqs * 2, &oc_full_d));

            // 3. Step-1 index_share call (qk_idx_proj=null): Q/gate/K/V match full; indexer untouched.
            let q_noidx_d = upload(&vec![0u16; tokens * q_heads * head_dim]);
            let g_noidx_d = upload(&vec![0u16; tokens * q_heads * head_dim]);
            let kc_noidx_d = upload(&vec![0u8; kv_bytes]);
            let vc_noidx_d = upload(&vec![0u8; kv_bytes]);
            let sentinel_ikc = vec![0x5Au8; idx_k_bytes];
            let ikc_noidx_d = upload(&sentinel_ikc);
            let tl_noidx_d = upload(&vec![2i32; seqs]);

            err(qsa_lib, unsafe {
                run(
                    ptr(&qg_d),
                    ptr(&k_d),
                    ptr(&v_d),
                    std::ptr::null(),
                    ptr(&qnw_d),
                    ptr(&knw_d),
                    std::ptr::null(),
                    std::ptr::null(),
                    ptr(&cos_d),
                    ptr(&sin_d),
                    ptr(&sm_d),
                    std::ptr::null(),
                    std::ptr::null(),
                    mptr(&q_noidx_d),
                    mptr(&g_noidx_d),
                    mptr(&kc_noidx_d),
                    mptr(&vc_noidx_d),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    mptr(&tl_noidx_d),
                    mptr::<u16>(&ikc_noidx_d),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    seqs as i32,
                    tokens as i32,
                    q_heads as i32,
                    kv_heads as i32,
                    head_dim as i32,
                    idx_heads as i32,
                    idx_head_dim as i32,
                    rotary_dim as i32,
                    rope_stride as i32,
                    compress_ratio as i32,
                    max_groups as i32,
                    0,
                    eps,
                    NULL,
                )
            });

            assert_eq!(
                download::<u16>(tokens * q_heads * head_dim, &q_noidx_d),
                download::<u16>(tokens * q_heads * head_dim, &q_out_d)
            );
            assert_eq!(
                download::<u16>(tokens * q_heads * head_dim, &g_noidx_d),
                download::<u16>(tokens * q_heads * head_dim, &g_out_d)
            );
            assert_eq!(download::<u8>(kv_bytes, &kc_noidx_d), download::<u8>(kv_bytes, &kc_full_d));
            assert_eq!(download::<u8>(kv_bytes, &vc_noidx_d), download::<u8>(kv_bytes, &vc_full_d));
            assert_eq!(download::<u8>(idx_k_bytes, &ikc_noidx_d), sentinel_ikc);
            assert_eq!(download::<i32>(seqs, &tl_noidx_d), vec![2i32; seqs]);
        }
    }

    #[test]
    fn mtp_qsa_append_self_index_sparse_boundary_and_inplace() {
        if !enabled() {
            return;
        }
        let qsa_lib = "dragha_engine_attn_qsa";
        init(qsa_lib);
        type AppendFn = unsafe extern "C" fn(
            *const i32,
            *const i32,
            *const i32,
            *const i32,
            *mut i32,
            *mut i32,
            i32,
            i32,
            i32,
            Stream,
        ) -> i32;
        let run = sym::<AppendFn>(qsa_lib, "qwen_qsa_mtp_append_self_index");

        let batch = 5usize;
        let stride = 2056usize;
        let bypass = 2048i32;

        // Seq 0: dense (ctx_len=100 <= 2048) -> dst_num_selected=100
        // Seq 1: boundary crossing 2048 -> 2049 with src_n=2048 (indexer bypass) -> dense [0..2048]
        // Seq 2: boundary crossing 2048 -> 2049 with src_n=0 -> dense [0..2048]
        // Seq 3: boundary crossing 2051 -> 2052 with src_n=2051 (groups <= top_groups) -> dense [0..2051]
        // Seq 4: normal sparse (ctx_len=5000, src_n=2049, new_pos=4999) -> appends 4999 at idx 2049
        let mut src_idx = vec![-1i32; batch * stride];
        for i in 0..2049 {
            src_idx[4 * stride + i] = (i * 2) as i32;
        }
        let src_num = vec![99i32, 2048, 0, 2051, 2049];
        let new_pos = vec![99i32, 2048, 2048, 2051, 4999];
        let ctx_lens = vec![100i32, 2049, 2049, 2052, 5000];

        let src_idx_d = upload(&src_idx);
        let src_num_d = upload(&src_num);
        let new_pos_d = upload(&new_pos);
        let ctx_d = upload(&ctx_lens);
        let dst_idx_d = upload(&vec![-9i32; batch * stride]);
        let dst_num_d = upload(&vec![-9i32; batch]);

        // Out-of-place
        err(qsa_lib, unsafe {
            run(
                ptr(&src_idx_d),
                ptr(&src_num_d),
                ptr(&new_pos_d),
                ptr(&ctx_d),
                mptr(&dst_idx_d),
                mptr(&dst_num_d),
                batch as i32,
                stride as i32,
                bypass,
                NULL,
            )
        });
        let got_idx = download::<i32>(batch * stride, &dst_idx_d);
        let got_num = download::<i32>(batch, &dst_num_d);
        assert_eq!(got_num, vec![100, 2049, 2049, 2052, 2050]);
        for &r in &[1usize, 2usize] {
            let expected: Vec<i32> = (0..2049).collect();
            assert_eq!(&got_idx[r * stride..r * stride + 2049], expected.as_slice());
        }
        let expected3: Vec<i32> = (0..2052).collect();
        assert_eq!(&got_idx[3 * stride..3 * stride + 2052], expected3.as_slice());
        for i in 0..2049 {
            assert_eq!(got_idx[4 * stride + i], (i * 2) as i32);
        }
        assert_eq!(got_idx[4 * stride + 2049], 4999);

        // In-place (dst == src)
        let ip_idx_d = upload(&src_idx);
        let ip_num_d = upload(&src_num);
        err(qsa_lib, unsafe {
            run(
                ptr(&ip_idx_d),
                ptr(&ip_num_d),
                ptr(&new_pos_d),
                ptr(&ctx_d),
                mptr(&ip_idx_d),
                mptr(&ip_num_d),
                batch as i32,
                stride as i32,
                bypass,
                NULL,
            )
        });
        let ip_idx = download::<i32>(batch * stride, &ip_idx_d);
        let ip_num = download::<i32>(batch, &ip_num_d);
        assert_eq!(ip_num, got_num);
        for r in 1..batch {
            let n = ip_num[r] as usize;
            assert_eq!(
                &ip_idx[r * stride..r * stride + n],
                &got_idx[r * stride..r * stride + n]
            );
        }
    }

    #[test]
    fn mtp_draft_sample_and_verify_greedy_match_reference() {
        if !enabled() {
            return;
        }
        let ops_lib = "dragha_engine_ops";
        init(ops_lib);
        type DraftSampleFn = unsafe extern "C" fn(
            *const f32,
            *const f32,
            *const f32,
            *const i32,
            *const i32,
            *const f32,
            *mut i32,
            *mut i32,
            *mut f32,
            *mut i32,
            i32,
            i32,
            i32,
            Stream,
        ) -> i32;
        type VerifyGreedyFn = unsafe extern "C" fn(
            *const i32,
            *const i32,
            *mut i32,
            *mut i32,
            i32,
            i32,
            Stream,
        ) -> i32;
        let run_draft = sym::<DraftSampleFn>(ops_lib, "qwen_mtp_draft_sample_top_k_top_p");
        let run_greedy = sym::<VerifyGreedyFn>(ops_lib, "qwen_mtp_verify_greedy");

        let vocab = 32768usize;
        let batch = 5usize;
        let max_cands = 32usize;
        let mut logits = vec![-12.0f32; batch * vocab];
        // Row 0: W-chat k=20, top_p=0.95, T=1.0 (1-pass warp-ballot fast path) with tie at 100/101
        logits[0 * vocab + 101] = 8.0;
        logits[0 * vocab + 100] = 8.0;
        for j in 2..25 {
            logits[0 * vocab + 500 + j] = 7.6 - (j as f32) * 0.25;
        }
        // Row 1: greedy T=0.0 with EOS suppression (peak 77 suppressed -> 88)
        logits[1 * vocab + 77] = 10.0;
        logits[1 * vocab + 88] = 6.5;
        // Row 2: pure top_p (top_k=-1, top_p=0.85, T=0.7) -> 3-pass histogram path
        logits[2 * vocab + 12000] = 11.0;
        logits[2 * vocab + 12001] = 10.5;
        logits[2 * vocab + 12002] = 9.5;
        logits[2 * vocab + 12003] = 5.0;
        // Row 3: top_k=48 > 32 (3-pass histogram path), keep > max_cands=32 -> cand_lens=0 fallback
        for j in 0..48 {
            logits[3 * vocab + 2000 + j] = 9.0 - (j as f32) * 0.01;
        }
        // Row 4: top_k=20, top_p=0.95, T=1.0, uniform near 0 -> top-1
        for j in 0..20 {
            logits[4 * vocab + 30000 + j] = 6.0 - (j as f32) * 0.3;
        }

        let temps = vec![1.0f32, 1e-5, 0.7, 1.0, 1.0];
        let top_ps = vec![0.95f32, 1.0, 0.85, 1.0, 0.95];
        let top_ks = vec![20i32, -1, -1, 48, 20];
        let sup_eos = vec![-1i32, 77, -1, -1, -1];
        let uniforms = vec![0.35f32, 0.5, 0.45, 0.5, 0.0];

        let l_d = upload(&logits);
        let t_d = upload(&temps);
        let p_d = upload(&top_ps);
        let k_d = upload(&top_ks);
        let e_d = upload(&sup_eos);
        let u_d = upload(&uniforms);
        let out_tok_d = CudaBuffer::alloc_bytes(batch * 4).unwrap();
        let out_cid_d = CudaBuffer::alloc_bytes(batch * max_cands * 4).unwrap();
        let out_cpr_d = CudaBuffer::alloc_bytes(batch * max_cands * 4).unwrap();
        let out_clen_d = CudaBuffer::alloc_bytes(batch * 4).unwrap();

        err(ops_lib, unsafe {
            run_draft(
                ptr(&l_d),
                ptr(&t_d),
                ptr(&p_d),
                ptr(&k_d),
                ptr(&e_d),
                ptr(&u_d),
                mptr(&out_tok_d),
                mptr(&out_cid_d),
                mptr(&out_cpr_d),
                mptr(&out_clen_d),
                batch as i32,
                vocab as i32,
                max_cands as i32,
                NULL,
            )
        });

        let got_tok = download::<i32>(batch, &out_tok_d);
        let got_cid = download::<i32>(batch * max_cands, &out_cid_d);
        let got_cpr = download::<f32>(batch * max_cands, &out_cpr_d);
        let got_clen = download::<i32>(batch, &out_clen_d);

        assert_eq!(got_tok[1], 88);
        assert_eq!(got_clen[1], 0);
        assert_eq!(got_clen[3], 0, "keep > max_cands must fall back to cand_len=0");
        assert_eq!(got_tok[4], 30000);

        for &r in &[0usize, 2usize, 4usize] {
            let (_, ref_dist) = ref_top_k_top_p_dist(
                &logits[r * vocab..(r + 1) * vocab],
                temps[r],
                top_ps[r],
                top_ks[r],
                sup_eos[r],
            );
            assert_eq!(got_clen[r] as usize, ref_dist.len(), "row {r} cand_len mismatch");
            let mut sum_p = 0.0f32;
            let mut acc = 0.0f32;
            let mut ref_tok = ref_dist.last().unwrap().0;
            let mut picked = false;
            for (i, &(rid, rp)) in ref_dist.iter().enumerate() {
                assert_eq!(got_cid[r * max_cands + i], rid, "row {r} cand {i} id mismatch");
                let gp = got_cpr[r * max_cands + i];
                assert!((gp - rp).abs() < 1e-5, "row {r} cand {i} prob {gp} vs {rp}");
                sum_p += gp;
                acc += rp;
                if !picked && uniforms[r] < acc {
                    ref_tok = rid;
                    picked = true;
                }
            }
            assert!((sum_p - 1.0).abs() < 1e-5, "row {r} probs must sum to 1, got {sum_p}");
            assert_eq!(got_tok[r], ref_tok, "row {r} sampled token mismatch");
        }

        // Greedy verifier (target batch-major [B, K+1], draft step-major [K, B])
        let b_g = 4usize;
        let k_g = 2usize;
        let target_ids: Vec<i32> = vec![
            10, 20, 30, // seq 0: accept 2, bonus 30
            11, 21, 31, // seq 1: accept 1, bonus 21
            12, 22, 32, // seq 2: accept 0, bonus 12
            13, 23, 33, // seq 3: accept 0, bonus 13
        ];
        // Step-major [K=2, B=4]:
        let draft_ids: Vec<i32> = vec![
            10, 11, 99, 98, // step 0
            20, 97, 22, 96, // step 1
        ];
        let t_g_d = upload(&target_ids);
        let d_g_d = upload(&draft_ids);
        let acc_d = CudaBuffer::alloc_bytes(b_g * 4).unwrap();
        let bon_d = CudaBuffer::alloc_bytes(b_g * 4).unwrap();
        err(ops_lib, unsafe {
            run_greedy(
                ptr(&t_g_d),
                ptr(&d_g_d),
                mptr(&acc_d),
                mptr(&bon_d),
                b_g as i32,
                k_g as i32,
                NULL,
            )
        });
        assert_eq!(download::<i32>(b_g, &acc_d), vec![2, 1, 0, 0]);
        assert_eq!(download::<i32>(b_g, &bon_d), vec![30, 21, 12, 13]);
    }

    #[test]
    fn mtp_verify_sample_lossless_case_a_and_case_b_and_min_tokens() {
        if !enabled() {
            return;
        }
        let ops_lib = "dragha_engine_ops";
        init(ops_lib);
        type DraftSampleFn = unsafe extern "C" fn(
            *const f32,
            *const f32,
            *const f32,
            *const i32,
            *const i32,
            *const f32,
            *mut i32,
            *mut i32,
            *mut f32,
            *mut i32,
            i32,
            i32,
            i32,
            Stream,
        ) -> i32;
        type VerifySampleFn = unsafe extern "C" fn(
            *const f32,
            *const i32,
            *const i32,
            *const f32,
            *const i32,
            *const f32,
            *const f32,
            *const i32,
            *const i32,
            *const i32,
            *const f32,
            *const f32,
            *mut i32,
            *mut i32,
            *mut i32,
            i32,
            i32,
            i32,
            i32,
            *mut c_void,
            usize,
            Stream,
        ) -> i32;
        let run_draft = sym::<DraftSampleFn>(ops_lib, "qwen_mtp_draft_sample_top_k_top_p");
        let run_verify = sym::<VerifySampleFn>(ops_lib, "qwen_mtp_verify_sample_top_k_top_p");

        // Part 1: Deterministic edge cases (mixed greedy + Case A + Case B + min_toks_rem EOS suppression)
        {
            let batch = 3usize;
            let num_spec = 2usize;
            let stride_t = num_spec + 1;
            let vocab = 2048usize;
            let max_cands = 32usize;
            let mut logits = vec![-20.0f32; batch * stride_t * vocab];

            // Seq 0: greedy T=0, eos=5, min_toks_rem=1 -> j=0 suppresses 5 (picks 6), j=1 allows 5 (picks 5), j=2 picks 7.
            logits[(0 * stride_t + 0) * vocab + 5] = 10.0;
            logits[(0 * stride_t + 0) * vocab + 6] = 8.0;
            logits[(0 * stride_t + 1) * vocab + 5] = 10.0;
            logits[(0 * stride_t + 1) * vocab + 6] = 8.0;
            logits[(0 * stride_t + 2) * vocab + 7] = 10.0;

            // Seq 1: Case A Dirac (T=1.0, k=20), j=0 has p(10)=0.2, p(11)=0.8; draft=10, u_accept=0.5 >= 0.2 -> reject!
            // Residual zeros out 10 -> MUST emit 11 regardless of u_bonus!
            logits[(1 * stride_t + 0) * vocab + 10] = 0.0;
            logits[(1 * stride_t + 0) * vocab + 11] = (4.0f32).ln();

            // Seq 2: Case B stochastic (T=1.0, k=20), j=0 p==q=[0.4,0.6] on (20,21) -> alpha=1.0 ALWAYS accept!
            // j=1 p=[0.2,0.8] on (30,31), q=[0.8,0.2] on (30,31), draft=30 -> alpha=0.25; u_accept=0.5 -> reject!
            // Residual max(0, p-q) has weight ONLY on 31 (0.8-0.2=0.6) -> MUST emit 31!
            logits[(2 * stride_t + 0) * vocab + 20] = (0.4f32).ln();
            logits[(2 * stride_t + 0) * vocab + 21] = (0.6f32).ln();
            logits[(2 * stride_t + 1) * vocab + 30] = (0.2f32).ln();
            logits[(2 * stride_t + 1) * vocab + 31] = (0.8f32).ln();

            // Step-major draft_ids [K=2, B=3]
            let draft_ids = vec![
                6i32, 10, 20, // step 0
                5, 11, 30, // step 1
            ];
            let mut dc_ids = vec![0i32; num_spec * batch * max_cands];
            let mut dc_probs = vec![0.0f32; num_spec * batch * max_cands];
            let mut dc_lens = vec![0i32; num_spec * batch];
            // Step 0, seq 2: q = [(20, 0.4), (21, 0.6)]
            dc_lens[0 * batch + 2] = 2;
            dc_ids[(0 * batch + 2) * max_cands + 0] = 20;
            dc_ids[(0 * batch + 2) * max_cands + 1] = 21;
            dc_probs[(0 * batch + 2) * max_cands + 0] = 0.4;
            dc_probs[(0 * batch + 2) * max_cands + 1] = 0.6;
            // Step 1, seq 2: q = [(30, 0.8), (31, 0.2)]
            dc_lens[1 * batch + 2] = 2;
            dc_ids[(1 * batch + 2) * max_cands + 0] = 30;
            dc_ids[(1 * batch + 2) * max_cands + 1] = 31;
            dc_probs[(1 * batch + 2) * max_cands + 0] = 0.8;
            dc_probs[(1 * batch + 2) * max_cands + 1] = 0.2;

            let temps = vec![0.0f32, 1.0, 1.0];
            let top_ps = vec![1.0f32, 0.95, 0.95];
            let top_ks = vec![-1i32, 20, 20];
            let eos_ids = vec![5i32, -1, -1];
            let min_rem = vec![1i32, 0, 0];
            let u_acc = vec![0.99f32, 0.99, 0.5, 0.5, 0.99, 0.5];
            let u_bon = vec![0.0f32; batch * stride_t];

            let l_d = upload(&logits);
            let di_d = upload(&draft_ids);
            let dci_d = upload(&dc_ids);
            let dcp_d = upload(&dc_probs);
            let dcl_d = upload(&dc_lens);
            let t_d = upload(&temps);
            let p_d = upload(&top_ps);
            let k_d = upload(&top_ks);
            let eos_d = upload(&eos_ids);
            let mr_d = upload(&min_rem);
            let ua_d = upload(&u_acc);
            let ub_d = upload(&u_bon);
            let acc_d = CudaBuffer::alloc_bytes(batch * 4).unwrap();
            let bon_d = CudaBuffer::alloc_bytes(batch * 4).unwrap();
            let ovf_d = CudaBuffer::alloc_bytes(4).unwrap();

            err(ops_lib, unsafe {
                run_verify(
                    ptr(&l_d),
                    ptr(&di_d),
                    ptr(&dci_d),
                    ptr(&dcp_d),
                    ptr(&dcl_d),
                    ptr(&t_d),
                    ptr(&p_d),
                    ptr(&k_d),
                    ptr(&eos_d),
                    ptr(&mr_d),
                    ptr(&ua_d),
                    ptr(&ub_d),
                    mptr(&acc_d),
                    mptr(&bon_d),
                    mptr(&ovf_d),
                    batch as i32,
                    num_spec as i32,
                    vocab as i32,
                    max_cands as i32,
                    NULL,
                    0,
                    NULL,
                )
            });
            assert_eq!(download::<i32>(1, &ovf_d)[0], 0);
            assert_eq!(download::<i32>(batch, &acc_d), vec![2, 0, 1]);
            assert_eq!(download::<i32>(batch, &bon_d), vec![7, 11, 31]);
        }

        // Part 2: Exact marginal-distribution losslessness for Case A & Case B (W-chat k=20, p=0.95, T=1.0).
        // Integrate over deterministic Halton/grid uniforms across 1280 trials and verify P(emit v) == p(v).
        {
            let vocab = 4096usize;
            let max_cands = 32usize;
            let support = [100i32, 200, 300, 400, 500, 600];
            let p_logits_vals = [3.2f32, 2.9, 2.5, 2.1, 1.7, 1.2];
            let q_logits_vals = [2.6f32, 3.3, 2.2, 2.4, 1.4, 1.9];
            let mut p_row = vec![-20.0f32; vocab];
            let mut q_row = vec![-20.0f32; vocab];
            for i in 0..support.len() {
                p_row[support[i] as usize] = p_logits_vals[i];
                q_row[support[i] as usize] = q_logits_vals[i];
            }
            let (_, ref_p) = ref_top_k_top_p_dist(&p_row, 1.0, 0.95, 20, -1);
            let (_, ref_q) = ref_top_k_top_p_dist(&q_row, 1.0, 0.95, 20, -1);

            let expected_case_b_acc: f32 = ref_p
                .iter()
                .map(|&(id, pv)| {
                    let qv = ref_q
                        .iter()
                        .find(|&&(qid, _)| qid == id)
                        .map(|&(_, v)| v)
                        .unwrap_or(0.0);
                    pv.min(qv)
                })
                .sum();

            // Run draft sampler once to produce exact device Q distribution for Case B.
            let q_row_d = upload(&q_row);
            let t1_d = upload(&[1.0f32]);
            let p1_d = upload(&[0.95f32]);
            let k1_d = upload(&[20i32]);
            let e1_d = upload(&[-1i32]);
            let u1_d = upload(&[0.0f32]);
            let dt1_d = CudaBuffer::alloc_bytes(4).unwrap();
            let dci1_d = CudaBuffer::alloc_bytes(max_cands * 4).unwrap();
            let dcp1_d = CudaBuffer::alloc_bytes(max_cands * 4).unwrap();
            let dcl1_d = CudaBuffer::alloc_bytes(4).unwrap();
            err(ops_lib, unsafe {
                run_draft(
                    ptr(&q_row_d),
                    ptr(&t1_d),
                    ptr(&p1_d),
                    ptr(&k1_d),
                    ptr(&e1_d),
                    ptr(&u1_d),
                    mptr(&dt1_d),
                    mptr(&dci1_d),
                    mptr(&dcp1_d),
                    mptr(&dcl1_d),
                    1,
                    vocab as i32,
                    max_cands as i32,
                    NULL,
                )
            });
            let q_cids = download::<i32>(max_cands, &dci1_d);
            let q_cprobs = download::<f32>(max_cands, &dcp1_d);
            let q_clen = download::<i32>(1, &dcl1_d)[0];
            assert_eq!(q_clen as usize, ref_q.len());

            // 1600 trials using a 40x40 stratified grid over (u_draft/u_bonus, u_accept) in batches of 64.
            let b_chunk = 64usize;
            let num_spec = 1usize;
            let stride_t = 2usize;
            let mut logits_batch = Vec::with_capacity(b_chunk * stride_t * vocab);
            for _ in 0..b_chunk * stride_t {
                logits_batch.extend_from_slice(&p_row);
            }
            let l_d = upload(&logits_batch);
            let t_d = upload(&vec![1.0f32; b_chunk]);
            let p_d = upload(&vec![0.95f32; b_chunk]);
            let k_d = upload(&vec![20i32; b_chunk]);
            let eos_d = upload(&vec![-1i32; b_chunk]);
            let mr_d = upload(&vec![0i32; b_chunk]);
            let mut dc_ids_b = vec![0i32; b_chunk * max_cands];
            let mut dc_probs_b = vec![0.0f32; b_chunk * max_cands];
            for s in 0..b_chunk {
                dc_ids_b[s * max_cands..(s + 1) * max_cands].copy_from_slice(&q_cids);
                dc_probs_b[s * max_cands..(s + 1) * max_cands].copy_from_slice(&q_cprobs);
            }
            let dci_d = upload(&dc_ids_b);
            let dcp_d = upload(&dc_probs_b);
            let dcl_b_d = upload(&vec![q_clen; b_chunk]);
            let dcl_a_d = upload(&vec![0i32; b_chunk]);
            let acc_d = CudaBuffer::alloc_bytes(b_chunk * 4).unwrap();
            let bon_d = CudaBuffer::alloc_bytes(b_chunk * 4).unwrap();
            let ovf_d = CudaBuffer::alloc_bytes(4).unwrap();

            for &case_b in &[false, true] {
                let mut counts = vec![0usize; support.len()];
                let mut total_acc = 0usize;
                let n_trials = 4096usize;
                let mut rng: u64 = if case_b { 0x9E3779B97F4A7C15 } else { 0xD1B54A32D192ED03 };
                let mut next_u = || -> f32 {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    ((rng >> 40) as f32) / ((1u32 << 24) as f32)
                };

                for _chunk in 0..(n_trials / b_chunk) {
                    let mut drafts = vec![0i32; b_chunk];
                    let mut u_acc = vec![0.0f32; b_chunk];
                    let mut u_bon = vec![0.0f32; b_chunk * stride_t];
                    for s in 0..b_chunk {
                        if case_b {
                            let ud = next_u();
                            let mut a = 0.0f32;
                            let mut tok = ref_q.last().unwrap().0;
                            for &(qid, qv) in &ref_q {
                                a += qv;
                                if ud < a {
                                    tok = qid;
                                    break;
                                }
                            }
                            drafts[s] = tok;
                        } else {
                            drafts[s] = support[1]; // fixed Dirac token
                        }
                        u_acc[s] = next_u();
                        u_bon[s * stride_t] = next_u();
                        u_bon[s * stride_t + 1] = next_u();
                    }
                    let di_d = upload(&drafts);
                    let ua_d = upload(&u_acc);
                    let ub_d = upload(&u_bon);
                    err(ops_lib, unsafe {
                        run_verify(
                            ptr(&l_d),
                            ptr(&di_d),
                            if case_b { ptr(&dci_d) } else { std::ptr::null() },
                            if case_b { ptr(&dcp_d) } else { std::ptr::null() },
                            if case_b { ptr(&dcl_b_d) } else { ptr(&dcl_a_d) },
                            ptr(&t_d),
                            ptr(&p_d),
                            ptr(&k_d),
                            ptr(&eos_d),
                            ptr(&mr_d),
                            ptr(&ua_d),
                            ptr(&ub_d),
                            mptr(&acc_d),
                            mptr(&bon_d),
                            mptr(&ovf_d),
                            b_chunk as i32,
                            num_spec as i32,
                            vocab as i32,
                            max_cands as i32,
                            NULL,
                            0,
                            NULL,
                        )
                    });
                    assert_eq!(download::<i32>(1, &ovf_d)[0], 0);
                    let got_acc = download::<i32>(b_chunk, &acc_d);
                    let got_bon = download::<i32>(b_chunk, &bon_d);
                    for s in 0..b_chunk {
                        let emitted = if got_acc[s] >= 1 {
                            total_acc += 1;
                            drafts[s]
                        } else {
                            got_bon[s]
                        };
                        let idx = support
                            .iter()
                            .position(|&x| x == emitted)
                            .expect("emitted token outside target support");
                        counts[idx] += 1;
                    }
                }
                for (i, &tok_id) in support.iter().enumerate() {
                    let emp = counts[i] as f32 / n_trials as f32;
                    let target_p = ref_p
                        .iter()
                        .find(|&&(id, _)| id == tok_id)
                        .map(|&(_, v)| v)
                        .unwrap_or(0.0);
                    assert!(
                        (emp - target_p).abs() < 0.025,
                        "case_b={case_b} tok={tok_id}: empirical {emp:.4} vs exact {target_p:.4}"
                    );
                }
                if case_b {
                    let emp_acc = total_acc as f32 / n_trials as f32;
                    assert!(
                        (emp_acc - expected_case_b_acc).abs() < 0.03,
                        "Case B acceptance rate {emp_acc:.4} vs theoretical {expected_case_b_acc:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn mtp_qsa_indexer_verify_multi_req_matches_reference() {
        if !enabled() {
            return;
        }
        let qsa_lib = "dragha_engine_attn_qsa";
        init(qsa_lib);
        type IdxPagedInt8Fn = unsafe extern "C" fn(
            *const u16,
            *const u16,
            *const i32,
            i32,
            i32,
            *const i32,
            *const i32,
            *mut f32,
            *mut i32,
            *mut i32,
            *mut i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            Stream,
        ) -> i32;
        let run = sym::<IdxPagedInt8Fn>(qsa_lib, "qwen_qsa_indexer_topk_paged_int8idx");

        // B=4 requests x (K+1)=3 queries = 12 queries (exercises warp-kernel verify path with req_indices != null).
        let batch = 4usize;
        let blk_sz = 3usize;
        let num_queries = batch * blk_sz;
        let idx_heads = 4usize;
        let idx_hd = 128usize;
        let ratio = 4usize;
        let top_groups = 16usize;
        let dense_bypass = 64i32;
        let rows_per_blk = 16usize;
        let blocks_per_req = 4usize; // 64 groups = 256 tokens per req
        let total_phys_blocks = batch * blocks_per_req;
        let row_bytes = (idx_hd + 4 + 15) & !15;
        let score_stride = 512usize;
        let sparse_stride = top_groups * ratio + ratio;

        let mut k_comp = vec![0u8; total_phys_blocks * rows_per_blk * row_bytes];
        for g in 0..(total_phys_blocks * rows_per_blk) {
            let off = g * row_bytes;
            for d in 0..idx_hd {
                let v = (((g * 17 + d * 13 + 5) % 25) as i8) - 12;
                k_comp[off + d] = v as u8;
            }
            let sc = 0.02f32 + ((g % 7) as f32) * 0.005;
            k_comp[off + idx_hd..off + idx_hd + 4].copy_from_slice(&sc.to_le_bytes());
        }
        let q_idx: Vec<u16> = (0..num_queries * idx_heads * idx_hd)
            .map(|i| bf((((i * 11 + 3) % 23) as isize - 11) as f32 * 0.07))
            .collect();
        // Permuted non-contiguous physical blocks per request.
        let mut block_tables = vec![0i32; batch * blocks_per_req];
        for r in 0..batch {
            for lb in 0..blocks_per_req {
                block_tables[r * blocks_per_req + lb] =
                    ((r * blocks_per_req + blocks_per_req - 1 - lb) % total_phys_blocks) as i32;
            }
        }
        let mut req_indices = Vec::with_capacity(num_queries);
        let mut ctx_lens = Vec::with_capacity(num_queries);
        for r in 0..batch {
            let base_ctx = 120 + r * 28;
            for t in 0..blk_sz {
                req_indices.push(r as i32);
                ctx_lens.push((base_ctx + t) as i32);
            }
        }

        let q_d = upload(&q_idx);
        let k_d = upload(&k_comp);
        let bt_d = upload(&block_tables);
        let ri_d = upload(&req_indices);
        let cl_d = upload(&ctx_lens);
        let sc_d = upload(&vec![0.0f32; num_queries * score_stride]);
        let sg_d = upload(&vec![-1i32; num_queries * top_groups]);
        let ti_d = upload(&vec![-1i32; num_queries * sparse_stride]);
        let ns_d = upload(&vec![0i32; num_queries]);

        err(qsa_lib, unsafe {
            run(
                ptr(&q_d),
                ptr::<u16>(&k_d),
                ptr(&bt_d),
                blocks_per_req as i32,
                rows_per_blk as i32,
                ptr(&ri_d),
                ptr(&cl_d),
                mptr(&sc_d),
                mptr(&sg_d),
                mptr(&ti_d),
                mptr(&ns_d),
                num_queries as i32,
                idx_heads as i32,
                idx_hd as i32,
                ratio as i32,
                top_groups as i32,
                sparse_stride as i32,
                score_stride as i32,
                dense_bypass,
                NULL,
            )
        });

        let got_scores = download::<f32>(num_queries * score_stride, &sc_d);
        let got_groups = download::<i32>(num_queries * top_groups, &sg_d);
        let got_ns = download::<i32>(num_queries, &ns_d);
        let inv_sqrt_d = (idx_hd as f32).sqrt().recip();

        for q in 0..num_queries {
            let r = req_indices[q] as usize;
            let ctx = ctx_lens[q] as usize;
            let groups = ctx / ratio;
            assert_eq!(got_ns[q] as usize, top_groups * ratio + (ctx % ratio));
            let mut ref_scores = Vec::with_capacity(groups);
            for g in 0..groups {
                let lb = g / rows_per_blk;
                let pb = block_tables[r * blocks_per_req + lb] as usize;
                let pg = pb * rows_per_blk + (g % rows_per_blk);
                let off = pg * row_bytes;
                let sc = f32::from_le_bytes(k_comp[off + idx_hd..off + idx_hd + 4].try_into().unwrap());
                let mut dot = 0.0f32;
                for h in 0..idx_heads {
                    let mut part = 0.0f32;
                    for d in 0..idx_hd {
                        let qv = fb(q_idx[(q * idx_heads + h) * idx_hd + d]);
                        let kv = (k_comp[off + d] as i8) as f32 * sc;
                        part += qv * kv;
                    }
                    dot += part.max(0.0);
                }
                let s = dot * inv_sqrt_d;
                assert!(
                    (got_scores[q * score_stride + g] - s).abs() < 1e-3,
                    "q={q} g={g}: got {} vs ref {}",
                    got_scores[q * score_stride + g],
                    s
                );
                ref_scores.push((g as i32, s));
            }
            ref_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let exp_g: Vec<i32> = ref_scores.iter().take(top_groups).map(|&(g, _)| g).collect();
            assert_eq!(
                &got_groups[q * top_groups..(q + 1) * top_groups],
                exp_g.as_slice(),
                "top-k groups mismatch for verify query q={q}"
            );
        }

        // Also exercise mixed-req triplet + partial tail (num_queries=5, req_indices=[0,1,2,3,0]).
        let mixed_q = 5usize;
        let mixed_req = vec![0i32, 1, 2, 3, 0];
        let mixed_ctx = vec![121i32, 149, 177, 205, 122];
        let mri_d = upload(&mixed_req);
        let mcl_d = upload(&mixed_ctx);
        let msc_d = upload(&vec![0.0f32; mixed_q * score_stride]);
        let msg_d = upload(&vec![-1i32; mixed_q * top_groups]);
        let mti_d = upload(&vec![-1i32; mixed_q * sparse_stride]);
        let mns_d = upload(&vec![0i32; mixed_q]);
        err(qsa_lib, unsafe {
            run(
                ptr::<u16>(&q_d),
                ptr::<u16>(&k_d),
                ptr::<i32>(&bt_d),
                blocks_per_req as i32,
                rows_per_blk as i32,
                ptr::<i32>(&mri_d),
                ptr::<i32>(&mcl_d),
                mptr::<f32>(&msc_d),
                mptr::<i32>(&msg_d),
                mptr::<i32>(&mti_d),
                mptr::<i32>(&mns_d),
                mixed_q as i32,
                idx_heads as i32,
                idx_hd as i32,
                ratio as i32,
                top_groups as i32,
                sparse_stride as i32,
                score_stride as i32,
                dense_bypass as i32,
                NULL,
            )
        });
        let mgot_scores = download::<f32>(mixed_q * score_stride, &msc_d);
        for q in 0..mixed_q {
            let r = mixed_req[q] as usize;
            let groups = (mixed_ctx[q] as usize) / ratio;
            for g in 0..groups {
                let lb = g / rows_per_blk;
                let pb = block_tables[r * blocks_per_req + lb] as usize;
                let phys_g = pb * rows_per_blk + (g % rows_per_blk);
                let off = phys_g * row_bytes;
                let sc = f32::from_le_bytes(k_comp[off + idx_hd..off + idx_hd + 4].try_into().unwrap());
                let mut dot = 0.0f32;
                for h in 0..idx_heads {
                    let mut part = 0.0f32;
                    for d in 0..idx_hd {
                        let qv = fb(q_idx[(q * idx_heads + h) * idx_hd + d]);
                        let kv = (k_comp[off + d] as i8) as f32 * sc;
                        part += qv * kv;
                    }
                    dot += part.max(0.0);
                }
                let s = dot * inv_sqrt_d;
                assert!(
                    (mgot_scores[q * score_stride + g] - s).abs() < 1e-3,
                    "mixed triplet q={q} g={g}: got {} vs ref {}",
                    mgot_scores[q * score_stride + g],
                    s
                );
            }
        }
    }

    #[test]
    fn moe_fp8_dispatch_and_fused_route_match_reference() {
        if !enabled() {
            return;
        }
        type RouteFn = unsafe extern "C" fn(
            *const i32,
            *const f32,
            i32,
            i32,
            i32,
            i32,
            *mut i32,
            *mut i32,
            *mut i32,
            *mut i32,
            *mut c_void,
            *mut i32,
            *mut i32,
            *mut f32,
            *mut i32,
            Stream,
        ) -> i32;
        type WsBytesFn = unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut i64) -> i32;
        type MoeFp8Fn = unsafe extern "C" fn(
            *const c_void,
            *const u8,
            *const f32,
            *const u8,
            *const f32,
            *const i32,
            *const f32,
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            *mut c_void,
            usize,
            Stream,
        ) -> i32;
        type MoeFp8PtrsFn = unsafe extern "C" fn(
            *const c_void,
            *const *const u8,
            *const *const f32,
            *const *const u8,
            *const *const f32,
            *const i32,
            *const f32,
            *mut c_void,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            *mut c_void,
            usize,
            Stream,
        ) -> i32;

        fn fp8_e4m3_to_f32(b: u8) -> f32 {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((b >> 3) & 0x0f) as i32;
            let mant = (b & 0x07) as f32;
            if exp == 0 {
                sign * (mant / 8.0) * 2.0f32.powi(-6)
            } else if exp == 15 && (b & 0x07) == 7 {
                f32::NAN
            } else {
                sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
            }
        }

        let lib = "dragha_engine_gemm_moe";
        init(lib);
        let run_route = sym::<RouteFn>(lib, "qwen_moe_route_tiles");
        let run_ws = sym::<WsBytesFn>(lib, "qwen_moe_fp8_workspace_bytes");
        let run_fwd = sym::<MoeFp8Fn>(lib, "qwen_moe_fp8_forward");
        let run_ptrs = sym::<MoeFp8PtrsFn>(lib, "qwen_moe_fp8_forward_ptrs");

        // Check both resident and pointer-table weights against an FP32 reference.
        let run_case = |tokens: usize,
                        hidden: usize,
                        inter: usize,
                        num_experts: usize,
                        top_k: usize,
                        test_route_details: bool| {
            let total_pairs = tokens * top_k;
            let x_bf16: Vec<u16> = (0..tokens * hidden)
                .map(|i| bf((((i * 19 + 7) % 41) as f32 - 20.0) * 0.04))
                .collect();
            // Deterministic finite E4M3 weights (0x28..0x3f -> ~0.25..1.875, alternating sign).
            let w13_stride = (2 * inter) * hidden;
            let w2_stride = hidden * inter;
            let w13_nb = (2 * inter) / 128;
            let w13_kb = hidden / 128;
            let w2_nb = hidden / 128;
            let w2_kb = inter / 128;
            let w13_sf_stride = w13_nb * w13_kb;
            let w2_sf_stride = w2_nb * w2_kb;

            let w13_fp8: Vec<u8> = (0..num_experts * w13_stride)
                .map(|i| {
                    let mag = 0x28u8 + ((i.wrapping_mul(13) + 5) % 20) as u8;
                    let sgn = if ((i.wrapping_mul(7) + 3) & 1) != 0 { 0x80u8 } else { 0u8 };
                    sgn | mag
                })
                .collect();
            let w13_sf: Vec<f32> = (0..num_experts * w13_sf_stride)
                .map(|i| 0.03 + ((i * 5 + 1) % 7) as f32 * 0.008)
                .collect();
            let w2_fp8: Vec<u8> = (0..num_experts * w2_stride)
                .map(|i| {
                    let mag = 0x28u8 + ((i.wrapping_mul(11) + 9) % 20) as u8;
                    let sgn = if ((i.wrapping_mul(5) + 1) & 1) != 0 { 0x80u8 } else { 0u8 };
                    sgn | mag
                })
                .collect();
            let w2_sf: Vec<f32> = (0..num_experts * w2_sf_stride)
                .map(|i| 0.03 + ((i * 3 + 2) % 7) as f32 * 0.007)
                .collect();

            let mut topk_idx = vec![0i32; total_pairs];
            let mut topk_w = vec![0.0f32; total_pairs];
            for t in 0..tokens {
                for s in 0..top_k {
                    let p = t * top_k + s;
                    // Force expert 3 to exceed m_tile=16 when tokens >= 20, plus distinct experts per slot.
                    let e = if s == 0 && tokens >= 20 {
                        3
                    } else {
                        ((t * 7 + s * 13 + 1) % num_experts) as i32
                    };
                    topk_idx[p] = e;
                    topk_w[p] = 0.25 + ((t + s) % 5) as f32 * 0.1;
                }
            }
            if test_route_details {
                // Exercise invalid expert (-1) and zero-weight slot filtering.
                topk_idx[top_k - 1] = -1;
                topk_w[top_k + top_k - 1] = 0.0;
            }

            let x_d = upload(&x_bf16);
            let w13_d = upload(&w13_fp8);
            let w13_sf_d = upload(&w13_sf);
            let w2_d = upload(&w2_fp8);
            let w2_sf_d = upload(&w2_sf);
            let idx_d = upload(&topk_idx);
            let rw_d = upload(&topk_w);

            if test_route_details {
                let m_tile = 16i32;
                let max_tiles = total_pairs + num_experts;
                let counts_d = upload(&vec![-99i32; num_experts]);
                let offs_d = upload(&vec![-99i32; num_experts + 1]);
                let curs_d = upload(&vec![-99i32; num_experts]);
                let toffs_d = upload(&vec![-99i32; num_experts]);
                let wt_d = upload(&vec![0i32; max_tiles * 4]);
                let nt_d = upload(&[-1i32]);
                let gtok_d = upload(&vec![-1i32; total_pairs]);
                let grw_d = upload(&vec![-1.0f32; total_pairs]);
                let s2g_d = upload(&vec![-99i32; total_pairs]);
                err(lib, unsafe {
                    run_route(
                        ptr::<i32>(&idx_d),
                        ptr::<f32>(&rw_d),
                        tokens as i32,
                        num_experts as i32,
                        top_k as i32,
                        m_tile,
                        mptr::<i32>(&counts_d),
                        mptr::<i32>(&offs_d),
                        mptr::<i32>(&curs_d),
                        mptr::<i32>(&toffs_d),
                        mptr::<c_void>(&wt_d),
                        mptr::<i32>(&nt_d),
                        mptr::<i32>(&gtok_d),
                        mptr::<f32>(&grw_d),
                        mptr::<i32>(&s2g_d),
                        NULL,
                    )
                });
                let counts = download::<i32>(num_experts, &counts_d);
                let offs = download::<i32>(num_experts + 1, &offs_d);
                let curs = download::<i32>(num_experts, &curs_d);
                let nt = download::<i32>(1, &nt_d)[0] as usize;
                let wt = download::<i32>(nt * 4, &wt_d);
                let gtok = download::<i32>(total_pairs, &gtok_d);
                let grw = download::<f32>(total_pairs, &grw_d);
                let s2g = download::<i32>(total_pairs, &s2g_d);
                let mut exp_counts = vec![0i32; num_experts];
                for p in 0..total_pairs {
                    let e = topk_idx[p];
                    if e >= 0 && (e as usize) < num_experts && topk_w[p] != 0.0 {
                        exp_counts[e as usize] += 1;
                    }
                }
                assert_eq!(counts, exp_counts, "fused route expert_counts mismatch");
                let mut run_tok = 0i32;
                let mut run_tile = 0usize;
                for e in 0..num_experts {
                    assert_eq!(offs[e], run_tok);
                    assert_eq!(curs[e], run_tok + exp_counts[e]);
                    let et = if exp_counts[e] > 0 {
                        ((exp_counts[e] + m_tile - 1) / m_tile) as usize
                    } else {
                        0
                    };
                    for t in 0..et {
                        let base = (run_tile + t) * 4;
                        assert_eq!(wt[base], e as i32);
                        assert_eq!(wt[base + 1], run_tok + (t as i32) * m_tile);
                        assert_eq!(
                            wt[base + 2],
                            m_tile.min(exp_counts[e] - (t as i32) * m_tile)
                        );
                    }
                    run_tok += exp_counts[e];
                    run_tile += et;
                }
                assert_eq!(offs[num_experts], run_tok);
                assert_eq!(nt, run_tile);
                assert!(exp_counts[3] >= 20, "expert 3 must split across >= 2 m_tile=16 tiles");
                for p in 0..total_pairs {
                    let e = topk_idx[p];
                    if e < 0 || (e as usize) >= num_experts || topk_w[p] == 0.0 {
                        assert_eq!(s2g[p], -1);
                    } else {
                        let pos = s2g[p] as usize;
                        assert!(pos >= offs[e as usize] as usize && pos < offs[e as usize + 1] as usize);
                        assert_eq!(gtok[pos], (p / top_k) as i32);
                        assert_eq!(grw[pos], topk_w[p]);
                    }
                }
            }

            let mut ws_bytes = 0i64;
            err(lib, unsafe {
                run_ws(
                    tokens as i32,
                    hidden as i32,
                    inter as i32,
                    num_experts as i32,
                    top_k as i32,
                    &mut ws_bytes,
                )
            });
            let ws_d = CudaBuffer::alloc_bytes(ws_bytes as usize).expect("ws alloc");
            let out_contig_d = upload(&vec![0u16; tokens * hidden]);
            err(lib, unsafe {
                run_fwd(
                    ptr::<c_void>(&x_d),
                    ptr::<u8>(&w13_d),
                    ptr::<f32>(&w13_sf_d),
                    ptr::<u8>(&w2_d),
                    ptr::<f32>(&w2_sf_d),
                    ptr::<i32>(&idx_d),
                    ptr::<f32>(&rw_d),
                    mptr::<c_void>(&out_contig_d),
                    tokens as i32,
                    hidden as i32,
                    inter as i32,
                    num_experts as i32,
                    top_k as i32,
                    0,
                    0,
                    ws_d.ptr as *mut c_void,
                    ws_bytes as usize,
                    NULL,
                )
            });
            let got_contig: Vec<f32> = download::<u16>(tokens * hidden, &out_contig_d)
                .into_iter()
                .map(fb)
                .collect();

            // The pointer-table path retains its own tile selection.
            let w13_base = w13_d.ptr as u64;
            let w13_sf_base = w13_sf_d.ptr as u64;
            let w2_base = w2_d.ptr as u64;
            let w2_sf_base = w2_sf_d.ptr as u64;
            let w13_ptrs_h: Vec<u64> = (0..num_experts)
                .map(|e| w13_base + (e * w13_stride) as u64)
                .collect();
            let w13_sf_ptrs_h: Vec<u64> = (0..num_experts)
                .map(|e| w13_sf_base + (e * w13_sf_stride * 4) as u64)
                .collect();
            let w2_ptrs_h: Vec<u64> = (0..num_experts)
                .map(|e| w2_base + (e * w2_stride) as u64)
                .collect();
            let w2_sf_ptrs_h: Vec<u64> = (0..num_experts)
                .map(|e| w2_sf_base + (e * w2_sf_stride * 4) as u64)
                .collect();
            let w13_ptrs_d = upload(&w13_ptrs_h);
            let w13_sf_ptrs_d = upload(&w13_sf_ptrs_h);
            let w2_ptrs_d = upload(&w2_ptrs_h);
            let w2_sf_ptrs_d = upload(&w2_sf_ptrs_h);
            let out_ptrs_d = upload(&vec![0u16; tokens * hidden]);
            err(lib, unsafe {
                run_ptrs(
                    ptr::<c_void>(&x_d),
                    ptr::<*const u8>(&w13_ptrs_d),
                    ptr::<*const f32>(&w13_sf_ptrs_d),
                    ptr::<*const u8>(&w2_ptrs_d),
                    ptr::<*const f32>(&w2_sf_ptrs_d),
                    ptr::<i32>(&idx_d),
                    ptr::<f32>(&rw_d),
                    mptr::<c_void>(&out_ptrs_d),
                    tokens as i32,
                    hidden as i32,
                    inter as i32,
                    num_experts as i32,
                    top_k as i32,
                    0,
                    0,
                    ws_d.ptr as *mut c_void,
                    ws_bytes as usize,
                    NULL,
                )
            });
            let got_ptrs: Vec<f32> = download::<u16>(tokens * hidden, &out_ptrs_d)
                .into_iter()
                .map(fb)
                .collect();

            // Contiguous and pointer-table paths must agree tightly (only scheduling order can differ).
            maxerr(&got_contig, &got_ptrs, 1e-3);

            // Score all small inputs and sample larger shapes for the FP32 check.
            let check_tokens = if hidden <= 256 && tokens <= 64 { tokens } else { 4.min(tokens) };
            let mut dot_num = 0.0f64;
            let mut nrm_a = 0.0f64;
            let mut nrm_b = 0.0f64;
            let mut max_abs = 0.0f32;
            for t in 0..check_tokens {
                let mut ref_out = vec![0.0f32; hidden];
                for s in 0..top_k {
                    let p = t * top_k + s;
                    let e_i32 = topk_idx[p];
                    let rw = topk_w[p];
                    if e_i32 < 0 || (e_i32 as usize) >= num_experts || rw == 0.0 {
                        continue;
                    }
                    let e = e_i32 as usize;
                    let mut mid = vec![0.0f32; inter];
                    for n in 0..inter {
                        let mut g_sum = 0.0f32;
                        let mut u_sum = 0.0f32;
                        let g_nb = n / 128;
                        let u_nb = (inter + n) / 128;
                        for kb in 0..w13_kb {
                            let sg = w13_sf[e * w13_sf_stride + g_nb * w13_kb + kb];
                            let su = w13_sf[e * w13_sf_stride + u_nb * w13_kb + kb];
                            let mut gp = 0.0f32;
                            let mut up = 0.0f32;
                            let k0 = kb * 128;
                            for k in k0..k0 + 128 {
                                let xv = fb(x_bf16[t * hidden + k]);
                                let gw = fp8_e4m3_to_f32(w13_fp8[e * w13_stride + n * hidden + k]);
                                let uw = fp8_e4m3_to_f32(
                                    w13_fp8[e * w13_stride + (inter + n) * hidden + k],
                                );
                                gp += xv * gw;
                                up += xv * uw;
                            }
                            g_sum += gp * sg;
                            u_sum += up * su;
                        }
                        mid[n] = silu(g_sum) * u_sum;
                    }
                    for h in 0..hidden {
                        let h_nb = h / 128;
                        let mut y_sum = 0.0f32;
                        for kb in 0..w2_kb {
                            let s2 = w2_sf[e * w2_sf_stride + h_nb * w2_kb + kb];
                            let mut yp = 0.0f32;
                            let k0 = kb * 128;
                            for k in k0..k0 + 128 {
                                let w2 = fp8_e4m3_to_f32(w2_fp8[e * w2_stride + h * inter + k]);
                                yp += mid[k] * w2;
                            }
                            y_sum += yp * s2;
                        }
                        ref_out[h] += y_sum * rw;
                    }
                }
                for h in 0..hidden {
                    let g = got_contig[t * hidden + h];
                    let r = ref_out[h];
                    assert!(g.is_finite(), "non-finite output at t={t} h={h}");
                    dot_num += (g as f64) * (r as f64);
                    nrm_a += (g as f64) * (g as f64);
                    nrm_b += (r as f64) * (r as f64);
                    max_abs = max_abs.max((g - r).abs());
                }
            }
            let cos = dot_num / (nrm_a.sqrt() * nrm_b.sqrt()).max(1e-12);
            assert!(
                cos > 0.995,
                "FP8 MoE cosine too low for T={tokens} H={hidden} I={inter}: cos={cos:.6} max_abs={max_abs:.4}"
            );
        };

        // Case 1: num_k_stages=2 (FC1) & num_k_stages=1 (FC2) boundary + m_count=20 > 16 multi-tile + route check.
        run_case(20, 256, 128, 16, 4, true);
        // Case 2: Exact Qwen4-35B-A3B verify shapes (C=4 total_q=12, C=16 total_q=48; num_k_stages=16 & 4).
        run_case(12, 2048, 512, 256, 8, false);
        run_case(48, 2048, 512, 256, 8, false);
        // Above the SM120 bulk-shape cutoff, auto selects BM128. With
        // DRAGHAENGINE_MOE_FP8_PREFILL_BM64=1 resident weights use BM64 instead.
        run_case(4101, 256, 128, 64, 4, false);
    }

    static MODELOPT_GLOBAL_MODE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct ModeResetGuard<F: FnOnce()>(Option<F>);
    impl<F: FnOnce()> ModeResetGuard<F> {
        fn new(f: F) -> Self {
            Self(Some(f))
        }
    }
    impl<F: FnOnce()> Drop for ModeResetGuard<F> {
        fn drop(&mut self) {
            if let Some(f) = self.0.take() {
                f();
            }
        }
    }

    fn modelopt_e4m3_to_f32(b: u8) -> f32 {
        let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as f32;
        if exp == 0 {
            sign * (mant / 8.0) * 2.0f32.powi(-6)
        } else if exp == 15 && (b & 0x07) == 7 {
            0.0f32
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        }
    }

    fn modelopt_e2m1_nib_to_f32(nib: u8) -> f32 {
        const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mag = LUT[(nib & 7) as usize];
        if (nib & 8) != 0 { -mag } else { mag }
    }

    fn modelopt_hadamard16_inplace(row: &mut [f32]) {
        assert_eq!(row.len() % 16, 0);
        for chunk in row.chunks_exact_mut(16) {
            let mut stride = 1usize;
            while stride < 16 {
                for base in (0..16).step_by(stride * 2) {
                    for i in 0..stride {
                        let a = chunk[base + i];
                        let b = chunk[base + i + stride];
                        chunk[base + i] = a + b;
                        chunk[base + i + stride] = a - b;
                    }
                }
                stride <<= 1;
            }
            for v in chunk.iter_mut() {
                *v *= 0.25;
            }
        }
    }

    fn modelopt_lcg_u01(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*state >> 40) as u32) | 1u32;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    fn modelopt_lcg_gauss(state: &mut u64) -> f32 {
        let u1 = modelopt_lcg_u01(state).clamp(1e-6, 1.0 - 1e-6);
        let u2 = modelopt_lcg_u01(state);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn modelopt_rel_l2(got: &[f32], reference: &[f32]) -> f32 {
        assert_eq!(got.len(), reference.len());
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&g, &r) in got.iter().zip(reference.iter()) {
            assert!(g.is_finite(), "non-finite GPU output {g}");
            let d = (g as f64) - (r as f64);
            num += d * d;
            den += (r as f64) * (r as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }

    #[test]
    fn modelopt_a1_gdn_fp8_state_decode_and_prefill_match_fp32_reference() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_gdn";
        init(lib);
        type DecodeF32Fn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *const u16, *const u16,
            *const u16, *const u16, *const u16,
            *mut f32, *mut u16,
            i32, i32, i32, i32, i32, f32, *const i32, Stream,
        ) -> i32;
        type DecodeFp8Fn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *const u16, *const u16,
            *const u16, *const u16, *const u16,
            *mut u8, *mut f32, *mut u16,
            i32, i32, i32, i32, i32, f32, *const i32, Stream,
        ) -> i32;
        type PrefillF32Fn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *const u16, *const u16,
            *const u16, *const u16, *const u16, *const i32,
            *mut f32, *mut u16,
            i32, i32, i32, i32, i32, i32, f32, *const i32, Stream,
        ) -> i32;
        type PrefillFp8Fn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *const u16, *const u16,
            *const u16, *const u16, *const u16, *const i32,
            *mut u8, *mut f32, *mut u16,
            i32, i32, i32, i32, i32, i32, f32, *const i32, Stream,
        ) -> i32;

        let dec_f32 = sym::<DecodeF32Fn>(lib, "qwen_gdn_recurrent_decode_indexed");
        let dec_fp8 = sym::<DecodeFp8Fn>(lib, "qwen_gdn_recurrent_decode_indexed_fp8");
        let pre_f32 = sym::<PrefillF32Fn>(lib, "qwen_gdn_chunkwise_prefill_indexed");
        let pre_fp8 = sym::<PrefillFp8Fn>(lib, "qwen_gdn_chunkwise_prefill_indexed_fp8");

        let eps = 1e-6f32;
        for &(kd, vd, seq_len) in &[(128usize, 128usize, 1usize), (128, 128, 64), (128, 128, 130), (64, 64, 16)] {
            let seqs = 2usize;
            let qk_heads = 4usize;
            let v_heads = 8usize;
            let num_slots = 4usize;
            let total_tokens = seqs * seq_len;
            let num_v_tiles = vd.div_ceil(64);
            let mut rng = 0xA1_1234_5678u64 ^ ((kd as u64) << 16) ^ (seq_len as u64);

            let q: Vec<u16> = (0..total_tokens * qk_heads * kd)
                .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.4))
                .collect();
            let k: Vec<u16> = (0..total_tokens * qk_heads * kd)
                .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.4))
                .collect();
            let v: Vec<u16> = (0..total_tokens * v_heads * vd)
                .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.5))
                .collect();
            let z: Vec<u16> = (0..total_tokens * v_heads * vd)
                .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.6))
                .collect();
            let a: Vec<u16> = (0..total_tokens * v_heads)
                .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.3 - 0.5))
                .collect();
            let b: Vec<u16> = (0..total_tokens * v_heads)
                .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.5))
                .collect();
            let a_log: Vec<u16> = (0..v_heads).map(|h| bf(-1.5 + (h as f32) * 0.1)).collect();
            let dt_bias: Vec<u16> = (0..v_heads).map(|h| bf(-0.2 + (h as f32) * 0.05)).collect();
            let nw: Vec<u16> = (0..vd).map(|i| bf(0.8 + ((i % 7) as f32) * 0.05)).collect();
            let cu_seqlens = vec![0i32, seq_len as i32, (2 * seq_len) as i32];
            let state_indices = vec![2i32, 0i32];

            let q_d = upload(&q);
            let k_d = upload(&k);
            let v_d = upload(&v);
            let z_d = upload(&z);
            let a_d = upload(&a);
            let b_d = upload(&b);
            let al_d = upload(&a_log);
            let dt_d = upload(&dt_bias);
            let nw_d = upload(&nw);
            let cu_d = upload(&cu_seqlens);
            let si_d = upload(&state_indices);

            let state_elems = num_slots * v_heads * kd * vd;
            let state_f32_d = upload(&vec![0.0f32; state_elems]);
            let state_fp8_d = upload(&vec![0u8; state_elems]);
            let scales_d = upload(&vec![1.0f32; num_slots * v_heads * num_v_tiles]);
            let out_f32_d = upload(&vec![0u16; total_tokens * v_heads * vd]);
            let out_fp8_d = upload(&vec![0u16; total_tokens * v_heads * vd]);

            err(lib, unsafe {
                pre_f32(
                    ptr(&q_d), ptr(&k_d), ptr(&v_d), ptr(&z_d), ptr(&a_d), ptr(&b_d),
                    ptr(&al_d), ptr(&dt_d), ptr(&nw_d), ptr(&cu_d),
                    mptr(&state_f32_d), mptr(&out_f32_d),
                    seqs as i32, total_tokens as i32, qk_heads as i32, v_heads as i32,
                    kd as i32, vd as i32, eps, ptr(&si_d), NULL,
                )
            });
            err(lib, unsafe {
                pre_fp8(
                    ptr(&q_d), ptr(&k_d), ptr(&v_d), ptr(&z_d), ptr(&a_d), ptr(&b_d),
                    ptr(&al_d), ptr(&dt_d), ptr(&nw_d), ptr(&cu_d),
                    mptr(&state_fp8_d), mptr(&scales_d), mptr(&out_fp8_d),
                    seqs as i32, total_tokens as i32, qk_heads as i32, v_heads as i32,
                    kd as i32, vd as i32, eps, ptr(&si_d), NULL,
                )
            });

            let got_f32: Vec<f32> = download::<u16>(total_tokens * v_heads * vd, &out_f32_d)
                .into_iter().map(fb).collect();
            let got_fp8: Vec<f32> = download::<u16>(total_tokens * v_heads * vd, &out_fp8_d)
                .into_iter().map(fb).collect();
            let rel = modelopt_rel_l2(&got_fp8, &got_f32);
            assert!(
                rel < 0.03,
                "A1 FP8 GDN prefill rel-L2 too high (kd={kd} vd={vd} T={seq_len}): {rel:.6}"
            );

            // Follow with 3 recurrent decode steps on the persisted FP8 vs FP32 states.
            for step in 0..3usize {
                let q1: Vec<u16> = (0..seqs * qk_heads * kd)
                    .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.4)).collect();
                let k1: Vec<u16> = (0..seqs * qk_heads * kd)
                    .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.4)).collect();
                let v1: Vec<u16> = (0..seqs * v_heads * vd)
                    .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.5)).collect();
                let z1: Vec<u16> = (0..seqs * v_heads * vd)
                    .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.6)).collect();
                let a1: Vec<u16> = (0..seqs * v_heads)
                    .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.3 - 0.5)).collect();
                let b1: Vec<u16> = (0..seqs * v_heads)
                    .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.5)).collect();
                let q1_d = upload(&q1);
                let k1_d = upload(&k1);
                let v1_d = upload(&v1);
                let z1_d = upload(&z1);
                let a1_d = upload(&a1);
                let b1_d = upload(&b1);
                let o1_f32_d = upload(&vec![0u16; seqs * v_heads * vd]);
                let o1_fp8_d = upload(&vec![0u16; seqs * v_heads * vd]);
                err(lib, unsafe {
                    dec_f32(
                        ptr(&q1_d), ptr(&k1_d), ptr(&v1_d), ptr(&z1_d), ptr(&a1_d), ptr(&b1_d),
                        ptr(&al_d), ptr(&dt_d), ptr(&nw_d),
                        mptr(&state_f32_d), mptr(&o1_f32_d),
                        seqs as i32, qk_heads as i32, v_heads as i32, kd as i32, vd as i32,
                        eps, ptr(&si_d), NULL,
                    )
                });
                err(lib, unsafe {
                    dec_fp8(
                        ptr(&q1_d), ptr(&k1_d), ptr(&v1_d), ptr(&z1_d), ptr(&a1_d), ptr(&b1_d),
                        ptr(&al_d), ptr(&dt_d), ptr(&nw_d),
                        mptr(&state_fp8_d), mptr(&scales_d), mptr(&o1_fp8_d),
                        seqs as i32, qk_heads as i32, v_heads as i32, kd as i32, vd as i32,
                        eps, ptr(&si_d), NULL,
                    )
                });
                let d_f32: Vec<f32> = download::<u16>(seqs * v_heads * vd, &o1_f32_d)
                    .into_iter().map(fb).collect();
                let d_fp8: Vec<f32> = download::<u16>(seqs * v_heads * vd, &o1_fp8_d)
                    .into_iter().map(fb).collect();
                let rel_dec = modelopt_rel_l2(&d_fp8, &d_f32);
                // First decode step after multi-token prefill has single-quantization FP8 noise (< 0.03; exact sim ~0.024);
                // rank-1 T=1 or subsequent re-quantized decode steps accumulate sqrt(step+1) E4M3 3-bit mantissa noise
                // (exact E4M3 sim: 0.0316..0.0400 -> assert < 0.05).
                let dec_tol = if seq_len >= 16 && step == 0 { 0.03 } else { 0.05 };
                assert!(
                    rel_dec < dec_tol,
                    "A1 FP8 GDN decode-after-prefill rel-L2 too high (kd={kd} T={seq_len} step={step}): {rel_dec:.6} (tol={dec_tol})"
                );
            }

            // Verify single-token FP8 decode stepping matches chunkwise prefill for T=64, kd=128.
            if kd == 128 && seq_len == 64 {
                let s_step_d = upload(&vec![0u8; state_elems]);
                let sc_step_d = upload(&vec![1.0f32; num_slots * v_heads * num_v_tiles]);
                let mut stepped = vec![0.0f32; total_tokens * v_heads * vd];
                for t in 0..seq_len {
                    let mut qt = vec![0u16; seqs * qk_heads * kd];
                    let mut kt = vec![0u16; seqs * qk_heads * kd];
                    let mut vt = vec![0u16; seqs * v_heads * vd];
                    let mut zt = vec![0u16; seqs * v_heads * vd];
                    let mut at = vec![0u16; seqs * v_heads];
                    let mut bt = vec![0u16; seqs * v_heads];
                    for s in 0..seqs {
                        let tok = s * seq_len + t;
                        qt[s * qk_heads * kd..(s + 1) * qk_heads * kd]
                            .copy_from_slice(&q[tok * qk_heads * kd..(tok + 1) * qk_heads * kd]);
                        kt[s * qk_heads * kd..(s + 1) * qk_heads * kd]
                            .copy_from_slice(&k[tok * qk_heads * kd..(tok + 1) * qk_heads * kd]);
                        vt[s * v_heads * vd..(s + 1) * v_heads * vd]
                            .copy_from_slice(&v[tok * v_heads * vd..(tok + 1) * v_heads * vd]);
                        zt[s * v_heads * vd..(s + 1) * v_heads * vd]
                            .copy_from_slice(&z[tok * v_heads * vd..(tok + 1) * v_heads * vd]);
                        at[s * v_heads..(s + 1) * v_heads]
                            .copy_from_slice(&a[tok * v_heads..(tok + 1) * v_heads]);
                        bt[s * v_heads..(s + 1) * v_heads]
                            .copy_from_slice(&b[tok * v_heads..(tok + 1) * v_heads]);
                    }
                    let qt_d = upload(&qt);
                    let kt_d = upload(&kt);
                    let vt_d = upload(&vt);
                    let zt_d = upload(&zt);
                    let at_d = upload(&at);
                    let bt_d = upload(&bt);
                    let ot_d = upload(&vec![0u16; seqs * v_heads * vd]);
                    err(lib, unsafe {
                        dec_fp8(
                            ptr(&qt_d), ptr(&kt_d), ptr(&vt_d), ptr(&zt_d), ptr(&at_d), ptr(&bt_d),
                            ptr(&al_d), ptr(&dt_d), ptr(&nw_d),
                            mptr(&s_step_d), mptr(&sc_step_d), mptr(&ot_d),
                            seqs as i32, qk_heads as i32, v_heads as i32, kd as i32, vd as i32,
                            eps, ptr(&si_d), NULL,
                        )
                    });
                    let ot = download::<u16>(seqs * v_heads * vd, &ot_d);
                    for s in 0..seqs {
                        let tok = s * seq_len + t;
                        for idx in 0..v_heads * vd {
                            stepped[tok * v_heads * vd + idx] = fb(ot[s * v_heads * vd + idx]);
                        }
                    }
                }
                let rel_step = modelopt_rel_l2(&stepped, &got_f32);
                // 64 consecutive per-step E4M3 state re-quantizations have exact theoretical
                // FP8 rel-L2 = 0.0499 on this seed; assert < 0.065.
                assert!(
                    rel_step < 0.065,
                    "A1 FP8 single-token stepping vs FP32 ref rel-L2={rel_step:.6}"
                );
                let scales_h = download::<f32>(num_slots * v_heads * num_v_tiles, &sc_step_d);
                for &sc in &scales_h {
                    assert!(sc.is_finite() && sc > 0.0, "A1 non-positive/non-finite FP8 state scale {sc}");
                }
            }
        }
    }

    #[test]
    fn modelopt_a2_qsa_kv_fp4_rotate_hadamard16_reduces_outlier_mse() {
        if !enabled() {
            return;
        }
        let _lock = MODELOPT_GLOBAL_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type SetRotateFn = unsafe extern "C" fn(i32) -> i32;
        type PrepBf16Fn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16,
            *const u16, *const u16, *const u16, *const u16,
            *const f32, *const f32, *const i32, *const i32, *const i32,
            *mut u16, *mut u16, *mut u16, *mut u16,
            *mut u16, *mut f32, *mut i32, *mut u16, *const i32, *mut i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, Stream,
        ) -> i32;
        type PrepFp4Fn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16,
            *const u16, *const u16, *const u16, *const u16,
            *const f32, *const f32, *const i32, *const i32, *const i32,
            *mut u16, *mut u16, *mut u8, *mut u8,
            *mut u16, *mut f32, *mut i32, *mut u16, *const i32, *mut i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, Stream,
        ) -> i32;
        type DecodeBf16Fn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *mut u16,
            *const i32, *const i32, i32, i32, *const i32, *const i32, i32,
            i32, i32, i32, i32, f32, i32, *mut c_void, usize, Stream,
        ) -> i32;
        type DecodeFp4Fn = unsafe extern "C" fn(
            *const u16, *const u8, *const u8, *const u16, *mut u16,
            *const i32, *const i32, i32, i32, *const i32, *const i32, i32,
            i32, i32, i32, i32, f32, i32, *mut c_void, usize, Stream,
        ) -> i32;

        let set_rot = sym::<SetRotateFn>(lib, "qwen_qsa_set_kv_fp4_rotate");
        let _guard = ModeResetGuard::new(|| {
            let _ = unsafe { set_rot(0) };
        });
        let prep_bf16 = sym::<PrepBf16Fn>(lib, "qwen_qsa_prep_kv_store");
        let prep_fp4 = sym::<PrepFp4Fn>(lib, "qwen_qsa_prep_kv_store_fp4");
        let dec_bf16 = sym::<DecodeBf16Fn>(lib, "qwen_qsa_split_kv_decode");
        let dec_fp4 = sym::<DecodeFp4Fn>(lib, "qwen_qsa_split_kv_decode_fp4");

        // 1. Exact orthogonality of H_16 on unquantized Q/K.
        let hd = 256usize;
        let mut rng = 0xA2_9876_5432u64;
        let q_vec: Vec<f32> = (0..hd).map(|_| modelopt_lcg_gauss(&mut rng)).collect();
        let k_vec: Vec<f32> = (0..hd).map(|_| modelopt_lcg_gauss(&mut rng)).collect();
        let dot_ref: f32 = q_vec.iter().zip(&k_vec).map(|(a, b)| a * b).sum();
        let mut q_rot = q_vec.clone();
        let mut k_rot = k_vec.clone();
        modelopt_hadamard16_inplace(&mut q_rot);
        modelopt_hadamard16_inplace(&mut k_rot);
        let dot_rot: f32 = q_rot.iter().zip(&k_rot).map(|(a, b)| a * b).sum();
        assert!(
            (dot_ref - dot_rot).abs() < 1e-5,
            "H_16 orthogonality failed: {dot_ref} vs {dot_rot}"
        );

        // 2. Spiky K (outlier=50.0 per 16-elem block, semantic signal=±2.5 on lanes 1..15);
        //    Q aligns with non-outlier dims and V uses exact E2M1 levels so K quant error dominates.
        let tokens = 32usize;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let rotary_dim = 64usize;
        let rope_stride = 64usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let row_bytes_fp4 = (hd / 2) + (hd / 16);

        let mut k_proj = vec![0u16; tokens * kv_heads * hd];
        let mut v_proj = vec![0u16; tokens * kv_heads * hd];
        let mut qg_proj = vec![0u16; tokens * q_heads * 2 * hd];
        for t in 0..tokens {
            let v_tok = ((t % 7) as f32) * 0.5 - 1.5; // exact E2M1 level
            for h in 0..kv_heads {
                for d in 0..hd {
                    let val = if (d & 15) == 0 {
                        if ((t + h + (d >> 4)) & 1) == 0 { 50.0f32 } else { -50.0f32 }
                    } else if ((t * 5 + h * 3 + d) % 4) < 2 {
                        2.5f32
                    } else {
                        -2.5f32
                    };
                    k_proj[(t * kv_heads + h) * hd + d] = bf(val);
                    v_proj[(t * kv_heads + h) * hd + d] = bf(v_tok);
                }
            }
            for h in 0..q_heads {
                let hkv = h / (q_heads / kv_heads);
                let base = (t * q_heads + h) * 2 * hd;
                for d in 0..hd {
                    let qv = if (d & 15) == 0 {
                        0.0f32
                    } else if ((3 * 5 + hkv * 3 + d) % 4) < 2 {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    qg_proj[base + d] = bf(qv);
                    qg_proj[base + hd + d] = bf(0.5f32);
                }
            }
        }
        let norm_w = vec![bf(-0.35f32); hd]; // zero-centered (1 + w) = 0.65 -> non-saturated softmax scores ~1.3
        let cos = vec![1.0f32; tokens * rope_stride];
        let sin = vec![0.0f32; tokens * rope_stride];
        let slots: Vec<i32> = (0..tokens as i32).collect();
        let ctx_lens = vec![tokens as i32];

        let qg_d = upload(&qg_proj);
        let kp_d = upload(&k_proj);
        let vp_d = upload(&v_proj);
        let nw_d = upload(&norm_w);
        let cos_d = upload(&cos);
        let sin_d = upload(&sin);
        let slots_d = upload(&slots);
        let ctx_d = upload(&ctx_lens);

        let q_bf16_d = upload(&vec![0u16; tokens * q_heads * hd]);
        let g_bf16_d = upload(&vec![0u16; tokens * q_heads * hd]);
        let kc_bf16_d = upload(&vec![0u16; tokens * kv_heads * hd]);
        let vc_bf16_d = upload(&vec![0u16; tokens * kv_heads * hd]);
        err(lib, unsafe {
            prep_bf16(
                ptr(&qg_d), ptr(&kp_d), ptr(&vp_d), std::ptr::null(),
                ptr(&nw_d), ptr(&nw_d), std::ptr::null(), std::ptr::null(),
                ptr(&cos_d), ptr(&sin_d), ptr(&slots_d), std::ptr::null(), std::ptr::null(),
                mptr(&q_bf16_d), mptr(&g_bf16_d), mptr(&kc_bf16_d), mptr(&vc_bf16_d),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut(),
                1, tokens as i32, q_heads as i32, kv_heads as i32, hd as i32,
                0, 0, rotary_dim as i32, rope_stride as i32, 4, 1, 0, 1e-6, NULL,
            )
        });
        let out_bf16_d = upload(&vec![0u16; q_heads * hd]);
        err(lib, unsafe {
            dec_bf16(
                ptr(&q_bf16_d), ptr(&kc_bf16_d), ptr(&vc_bf16_d), ptr(&g_bf16_d), mptr(&out_bf16_d),
                ptr(&ctx_d), std::ptr::null(), 0, 0, std::ptr::null(), std::ptr::null(), 0,
                1, q_heads as i32, kv_heads as i32, hd as i32, scale, 2048, NULL, 0, NULL,
            )
        });
        let ref_out: Vec<f32> = download::<u16>(q_heads * hd, &out_bf16_d).into_iter().map(fb).collect();
        let q_bf16_h: Vec<f32> = download::<u16>(q_heads * hd, &q_bf16_d).into_iter().map(fb).collect();

        let run_fp4 = |rot: i32| -> (Vec<f32>, Vec<f32>) {
            err(lib, unsafe { set_rot(rot) });
            let q_d = upload(&vec![0u16; tokens * q_heads * hd]);
            let g_d = upload(&vec![0u16; tokens * q_heads * hd]);
            let kc_d = upload(&vec![0u8; tokens * kv_heads * row_bytes_fp4]);
            let vc_d = upload(&vec![0u8; tokens * kv_heads * row_bytes_fp4]);
            err(lib, unsafe {
                prep_fp4(
                    ptr(&qg_d), ptr(&kp_d), ptr(&vp_d), std::ptr::null(),
                    ptr(&nw_d), ptr(&nw_d), std::ptr::null(), std::ptr::null(),
                    ptr(&cos_d), ptr(&sin_d), ptr(&slots_d), std::ptr::null(), std::ptr::null(),
                    mptr(&q_d), mptr(&g_d), mptr(&kc_d), mptr(&vc_d),
                    std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                    std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut(),
                    1, tokens as i32, q_heads as i32, kv_heads as i32, hd as i32,
                    0, 0, rotary_dim as i32, rope_stride as i32, 4, 1, 0, 1e-6, NULL,
                )
            });
            let out_d = upload(&vec![0u16; q_heads * hd]);
            err(lib, unsafe {
                dec_fp4(
                    ptr(&q_d), ptr(&kc_d), ptr(&vc_d), ptr(&g_d), mptr(&out_d),
                    ptr(&ctx_d), std::ptr::null(), 0, 0, std::ptr::null(), std::ptr::null(), 0,
                    1, q_heads as i32, kv_heads as i32, hd as i32, scale, 2048, NULL, 0, NULL,
                )
            });
            let o = download::<u16>(q_heads * hd, &out_d).into_iter().map(fb).collect();
            let q0 = download::<u16>(q_heads * hd, &q_d).into_iter().map(fb).collect();
            (o, q0)
        };

        let (out_unrot, _) = run_fp4(0);
        let (out_rot, q0_rot) = run_fp4(1);

        // Verify GPU H_16 on q_out matches CPU H_16 directly.
        let mut expected_q0 = q_bf16_h.clone();
        for h in 0..q_heads {
            modelopt_hadamard16_inplace(&mut expected_q0[h * hd..(h + 1) * hd]);
        }
        maxerr(&q0_rot, &expected_q0, 2e-2);

        let mse = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = (x as f64) - (y as f64);
                    d * d
                })
                .sum::<f64>()
                / (a.len() as f64)
        };
        let mse_unrot = mse(&out_unrot, &ref_out);
        let mse_rot = mse(&out_rot, &ref_out);
        assert!(
            mse_rot * 3.0 <= mse_unrot,
            "A2 H_16 rotation did not reduce spiky-K FP4 MSE by >=3x: mse_rot={mse_rot:.6e} mse_unrot={mse_unrot:.6e}"
        );
    }

    #[test]
    fn modelopt_a3_qsa_fp8k_fp4v_prep_prefill_decode_match_reference() {
        if !enabled() {
            return;
        }
        let _lock = MODELOPT_GLOBAL_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type PrepMixedFn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16,
            *const u16, *const u16, *const u16, *const u16,
            *const f32, *const f32, *const i32, *const i32, *const i32,
            *mut u16, *mut u16, *mut u8, *mut u8,
            *mut u16, *mut f32, *mut i32, *mut u16, *const i32, *mut i32,
            i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, Stream,
        ) -> i32;
        type PrefillMixedFn = unsafe extern "C" fn(
            *const u16, *const u8, *const u8, *const u16, *mut u16,
            *const i32, *const i32, *const i32, i32, i32,
            *const i32, *const i32, i32, i32,
            i32, i32, i32, i32, f32, f32, i32, Stream,
        ) -> i32;
        type DecodeMixedFn = unsafe extern "C" fn(
            *const u16, *const u8, *const u8, *const u16, *mut u16,
            *const i32, *const i32, i32, i32, *const i32, *const i32, i32,
            i32, i32, i32, i32, f32, i32, *mut c_void, usize, Stream,
        ) -> i32;

        let prep_fn = sym::<PrepMixedFn>(lib, "qwen_qsa_prep_kv_store_fp8k_fp4v_int8idx");
        let prefill_fn = sym::<PrefillMixedFn>(lib, "qwen_qsa_prefill_fa4_fp8k_fp4v");
        let decode_fn = sym::<DecodeMixedFn>(lib, "qwen_qsa_split_kv_decode_fp8k_fp4v");

        let tokens = 40usize;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let hd = 256usize;
        let idx_heads = 4usize;
        let idx_hd = 128usize;
        let rotary_dim = 64usize;
        let rope_stride = 64usize;
        let block_size = 16usize;
        let max_blocks = 4usize;
        let k_row_bytes = (hd + 19) & !15; // 272 B/head
        let v_row_bytes = (hd / 2) + (hd / 16); // 144 B/head
        assert_eq!(k_row_bytes, 272);
        assert_eq!(v_row_bytes, 144);
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut rng = 0xA3_DEAD_BEEFu64;
        let qg: Vec<u16> = (0..tokens * q_heads * 2 * hd)
            .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.6)).collect();
        let kp: Vec<u16> = (0..tokens * kv_heads * hd)
            .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.6)).collect();
        let vp: Vec<u16> = (0..tokens * kv_heads * hd)
            .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.6)).collect();
        let qk_idx: Vec<u16> = (0..tokens * (idx_heads + 1) * idx_hd)
            .map(|_| bf(modelopt_lcg_gauss(&mut rng) * 0.4)).collect();
        let q_nw: Vec<u16> = (0..hd).map(|i| bf(((i % 5) as f32 - 2.0) * 0.05)).collect();
        let k_nw: Vec<u16> = (0..hd).map(|i| bf(((i % 7) as f32 - 3.0) * 0.04)).collect();
        let idx_nw = vec![bf(0.0f32); idx_hd];
        let mut cos = vec![0.0f32; tokens * rope_stride];
        let mut sin = vec![0.0f32; tokens * rope_stride];
        for t in 0..tokens {
            for r in 0..rope_stride {
                let ang = (t as f32) * 0.05 / (1.0 + (r as f32) * 0.2);
                cos[t * rope_stride + r] = ang.cos();
                sin[t * rope_stride + r] = ang.sin();
            }
        }
        // Permuted paged blocks [2, 0, 3] covering 48 slots (> 40 tokens).
        let block_table = vec![2i32, 0i32, 3i32, 1i32];
        let slot_mapping: Vec<i32> = (0..tokens)
            .map(|t| block_table[t / block_size] * (block_size as i32) + (t % block_size) as i32)
            .collect();
        let total_slots = max_blocks * block_size;
        let cu_seqlens = vec![0i32, tokens as i32];
        let state_indices = vec![0i32];
        let idx_k_slots: Vec<i32> = (0..tokens / 4).map(|g| g as i32).collect();

        let qg_d = upload(&qg);
        let kp_d = upload(&kp);
        let vp_d = upload(&vp);
        let qk_idx_d = upload(&qk_idx);
        let q_nw_d = upload(&q_nw);
        let k_nw_d = upload(&k_nw);
        let idx_nw_d = upload(&idx_nw);
        let cos_d = upload(&cos);
        let sin_d = upload(&sin);
        let slots_d = upload(&slot_mapping);
        let cu_d = upload(&cu_seqlens);
        let si_d = upload(&state_indices);
        let bt_d = upload(&block_table);
        let idx_slots_d = upload(&idx_k_slots);

        let q_out_d = upload(&vec![0u16; tokens * q_heads * hd]);
        let g_out_d = upload(&vec![0u16; tokens * q_heads * hd]);
        let kc_d = upload(&vec![0u8; total_slots * kv_heads * k_row_bytes]);
        let vc_d = upload(&vec![0u8; total_slots * kv_heads * v_row_bytes]);
        let qi_out_d = upload(&vec![0u16; tokens * idx_heads * idx_hd]);
        let tail_st_d = upload(&vec![0.0f32; 3 * 3 * idx_hd]);
        let tail_len_d = upload(&vec![0i32; 1]);
        // INT8 idx row bytes: 128 + 4 = 132 -> 66 u16s (allocate generous buffer).
        let idx_kc_d = upload(&vec![0u16; 32 * idx_hd]);
        let out_cnt_d = upload(&vec![0i32; 2]);

        err(lib, unsafe {
            prep_fn(
                ptr(&qg_d), ptr(&kp_d), ptr(&vp_d), ptr(&qk_idx_d),
                ptr(&q_nw_d), ptr(&k_nw_d), ptr(&idx_nw_d), ptr(&idx_nw_d),
                ptr(&cos_d), ptr(&sin_d), ptr(&slots_d), ptr(&cu_d), ptr(&si_d),
                mptr(&q_out_d), mptr(&g_out_d), mptr(&kc_d), mptr(&vc_d),
                mptr(&qi_out_d), mptr(&tail_st_d), mptr(&tail_len_d),
                mptr(&idx_kc_d), ptr(&idx_slots_d), mptr(&out_cnt_d),
                1, tokens as i32, q_heads as i32, kv_heads as i32, hd as i32,
                idx_heads as i32, idx_hd as i32, rotary_dim as i32, rope_stride as i32,
                4, 16, 0, 1e-6, NULL,
            )
        });

        // Download packed FP8-K and FP4-V caches and dequantize on CPU as exact reference.
        let q_h: Vec<f32> = download::<u16>(tokens * q_heads * hd, &q_out_d).into_iter().map(fb).collect();
        let g_h: Vec<f32> = download::<u16>(tokens * q_heads * hd, &g_out_d).into_iter().map(fb).collect();
        let kc_h = download::<u8>(total_slots * kv_heads * k_row_bytes, &kc_d);
        let vc_h = download::<u8>(total_slots * kv_heads * v_row_bytes, &vc_d);

        let deq_k = |slot: usize, hkv: usize| -> Vec<f32> {
            let row = &kc_h[(slot * kv_heads + hkv) * k_row_bytes..(slot * kv_heads + hkv + 1) * k_row_bytes];
            let sc = f32::from_le_bytes([row[hd], row[hd + 1], row[hd + 2], row[hd + 3]]);
            (0..hd).map(|d| modelopt_e4m3_to_f32(row[d]) * sc).collect()
        };
        let deq_v = |slot: usize, hkv: usize| -> Vec<f32> {
            let row = &vc_h[(slot * kv_heads + hkv) * v_row_bytes..(slot * kv_heads + hkv + 1) * v_row_bytes];
            (0..hd)
                .map(|d| {
                    let byte = row[d >> 1];
                    let nib = if (d & 1) == 0 { byte & 0xF } else { byte >> 4 };
                    let sc = modelopt_e4m3_to_f32(row[(hd >> 1) + (d >> 4)]);
                    modelopt_e2m1_nib_to_f32(nib) * sc
                })
                .collect()
        };

        let mut k_deq = vec![vec![0.0f32; hd]; tokens * kv_heads];
        let mut v_deq = vec![vec![0.0f32; hd]; tokens * kv_heads];
        for t in 0..tokens {
            let slot = slot_mapping[t] as usize;
            for hkv in 0..kv_heads {
                k_deq[t * kv_heads + hkv] = deq_k(slot, hkv);
                v_deq[t * kv_heads + hkv] = deq_v(slot, hkv);
            }
        }

        let cpu_attn_row = |ql: usize, hq: usize, k_positions: &[usize]| -> Vec<f32> {
            let hkv = hq / (q_heads / kv_heads);
            let q_row = &q_h[(ql * q_heads + hq) * hd..(ql * q_heads + hq + 1) * hd];
            let g_row = &g_h[(ql * q_heads + hq) * hd..(ql * q_heads + hq + 1) * hd];
            let mut scores = Vec::with_capacity(k_positions.len());
            let mut mx = f32::NEG_INFINITY;
            for &kp_i in k_positions {
                let k_row = &k_deq[kp_i * kv_heads + hkv];
                let dot: f32 = q_row.iter().zip(k_row).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let denom: f32 = exps.iter().sum();
            let mut out = vec![0.0f32; hd];
            for (idx_p, &kp_i) in k_positions.iter().enumerate() {
                let w = exps[idx_p] / denom;
                let v_row = &v_deq[kp_i * kv_heads + hkv];
                for d in 0..hd {
                    out[d] += w * v_row[d];
                }
            }
            for d in 0..hd {
                out[d] *= sigmoid(g_row[d]);
            }
            out
        };

        // 1. Dense FA4 prefill FP8K/FP4V
        let ctx_kv_d = upload(&vec![tokens as i32]);
        let pre_dense_d = upload(&vec![0u16; tokens * q_heads * hd]);
        err(lib, unsafe {
            prefill_fn(
                ptr(&q_out_d), ptr(&kc_d), ptr(&vc_d), ptr(&g_out_d), mptr(&pre_dense_d),
                ptr(&cu_d), ptr(&ctx_kv_d), ptr(&bt_d), max_blocks as i32, block_size as i32,
                std::ptr::null(), std::ptr::null(), 0, 0,
                1, q_heads as i32, kv_heads as i32, hd as i32, scale, 8.0, 2048, NULL,
            )
        });
        let got_dense: Vec<f32> = download::<u16>(tokens * q_heads * hd, &pre_dense_d)
            .into_iter().map(fb).collect();
        let mut max_dense_err = 0.0f32;
        for ql in [0usize, 15, 31, 39] {
            let ks: Vec<usize> = (0..=ql).collect();
            for hq in 0..q_heads {
                let expected = cpu_attn_row(ql, hq, &ks);
                let got = &got_dense[(ql * q_heads + hq) * hd..(ql * q_heads + hq + 1) * hd];
                for d in 0..hd {
                    max_dense_err = max_dense_err.max((got[d] - expected[d]).abs());
                }
            }
        }
        assert!(max_dense_err < 2e-2, "A3 dense prefill max_abs_err={max_dense_err}");

        // 2. Sparse per-query prefill FP8K/FP4V (dense_bypass_len=16 exercises qsa_sparse_per_query_gqa_tc_kernel)
        let sparse_stride = 24usize;
        let mut tok_idx = vec![0i32; tokens * sparse_stride];
        let mut num_sel = vec![0i32; tokens];
        for ql in 0..tokens {
            let clen = ql + 1;
            if clen <= 16 {
                num_sel[ql] = clen as i32;
                for p in 0..clen {
                    tok_idx[ql * sparse_stride + p] = p as i32;
                }
            } else {
                // Select 12 valid causal positions (< clen) to force sparse path.
                let sel = 12usize;
                num_sel[ql] = sel as i32;
                for p in 0..sel {
                    tok_idx[ql * sparse_stride + p] = ((p * (clen - 1)) / (sel - 1)) as i32;
                }
            }
        }
        let tidx_d = upload(&tok_idx);
        let nsel_d = upload(&num_sel);
        let pre_sparse_d = upload(&vec![0u16; tokens * q_heads * hd]);
        err(lib, unsafe {
            prefill_fn(
                ptr(&q_out_d), ptr(&kc_d), ptr(&vc_d), ptr(&g_out_d), mptr(&pre_sparse_d),
                ptr(&cu_d), ptr(&ctx_kv_d), ptr(&bt_d), max_blocks as i32, block_size as i32,
                ptr(&tidx_d), ptr(&nsel_d), sparse_stride as i32, 1,
                1, q_heads as i32, kv_heads as i32, hd as i32, scale, 8.0, 16, NULL,
            )
        });
        let got_sparse: Vec<f32> = download::<u16>(tokens * q_heads * hd, &pre_sparse_d)
            .into_iter().map(fb).collect();
        let mut max_sparse_err = 0.0f32;
        for ql in [5usize, 15, 20, 39] {
            let ks: Vec<usize> = if ql + 1 <= 16 {
                (0..=ql).collect()
            } else {
                (0..num_sel[ql] as usize)
                    .map(|p| tok_idx[ql * sparse_stride + p] as usize)
                    .collect()
            };
            for hq in 0..q_heads {
                let expected = cpu_attn_row(ql, hq, &ks);
                let got = &got_sparse[(ql * q_heads + hq) * hd..(ql * q_heads + hq + 1) * hd];
                for d in 0..hd {
                    max_sparse_err = max_sparse_err.max((got[d] - expected[d]).abs());
                }
            }
        }
        assert!(max_sparse_err < 2e-2, "A3 sparse prefill max_abs_err={max_sparse_err}");

        // 3. Split-KV decode FP8K/FP4V for last token (ql = tokens - 1)
        let last_q: Vec<u16> = q_h[(tokens - 1) * q_heads * hd..tokens * q_heads * hd]
            .iter().map(|&x| bf(x)).collect();
        let last_g: Vec<u16> = g_h[(tokens - 1) * q_heads * hd..tokens * q_heads * hd]
            .iter().map(|&x| bf(x)).collect();
        let last_q_d = upload(&last_q);
        let last_g_d = upload(&last_g);
        let dec_out_d = upload(&vec![0u16; q_heads * hd]);
        err(lib, unsafe {
            decode_fn(
                ptr(&last_q_d), ptr(&kc_d), ptr(&vc_d), ptr(&last_g_d), mptr(&dec_out_d),
                ptr(&ctx_kv_d), ptr(&bt_d), max_blocks as i32, block_size as i32,
                std::ptr::null(), std::ptr::null(), 0,
                1, q_heads as i32, kv_heads as i32, hd as i32, scale, 2048, NULL, 0, NULL,
            )
        });
        let got_dec: Vec<f32> = download::<u16>(q_heads * hd, &dec_out_d).into_iter().map(fb).collect();
        let all_ks: Vec<usize> = (0..tokens).collect();
        let mut max_dec_err = 0.0f32;
        for hq in 0..q_heads {
            let expected = cpu_attn_row(tokens - 1, hq, &all_ks);
            let got = &got_dec[hq * hd..(hq + 1) * hd];
            for d in 0..hd {
                max_dec_err = max_dec_err.max((got[d] - expected[d]).abs());
            }
        }
        assert!(max_dec_err < 2e-2, "A3 split-KV decode max_abs_err={max_dec_err}");
    }

    #[test]
    fn modelopt_a4_qsa_skip_softmax_bit_exact_at_zero_and_accurate_at_1e4() {
        if !enabled() {
            return;
        }
        let _lock = MODELOPT_GLOBAL_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let lib = "dragha_engine_attn_qsa";
        init(lib);
        type SetSkipFn = unsafe extern "C" fn(f32) -> i32;
        type PrefillFn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *mut u16,
            *const i32, *const i32, *const i32, i32, i32,
            *const i32, *const i32, i32, i32,
            i32, i32, i32, i32, f32, f32, i32, Stream,
        ) -> i32;
        type DecodeFn = unsafe extern "C" fn(
            *const u16, *const u16, *const u16, *const u16, *mut u16,
            *const i32, *const i32, i32, i32, *const i32, *const i32, i32,
            i32, i32, i32, i32, f32, i32, *mut c_void, usize, Stream,
        ) -> i32;

        let set_skip = sym::<SetSkipFn>(lib, "qwen_qsa_set_skip_softmax_threshold");
        let _guard = ModeResetGuard::new(|| {
            let _ = unsafe { set_skip(0.0) };
        });
        // Reject out-of-range thresholds.
        assert_ne!(unsafe { set_skip(-1e-3) }, 0);
        assert_ne!(unsafe { set_skip(0.25) }, 0);
        assert_ne!(unsafe { set_skip(f32::NAN) }, 0);
        err(lib, unsafe { set_skip(0.0) });

        let prefill_fn = sym::<PrefillFn>(lib, "qwen_qsa_prefill_fa4");
        let decode_fn = sym::<DecodeFn>(lib, "qwen_qsa_split_kv_decode");

        let seqlen = 128usize;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let hd = 256usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut rng = 0xA4_CAFE_BABEu64;

        // Construct peaked attention: token 0 has huge Q·K alignment (~32 nats), tiles 1..7 have ~0.
        let mut q = vec![0u16; seqlen * q_heads * hd];
        let mut k = vec![0u16; seqlen * kv_heads * hd];
        let mut v = vec![0u16; seqlen * kv_heads * hd];
        let gate = vec![bf(0.5f32); seqlen * q_heads * hd];
        for t in 0..seqlen {
            for h in 0..kv_heads {
                for d in 0..hd {
                    let kv_val = if t == 0 {
                        2.0f32
                    } else {
                        modelopt_lcg_gauss(&mut rng) * 0.05
                    };
                    k[(t * kv_heads + h) * hd + d] = bf(kv_val);
                    v[(t * kv_heads + h) * hd + d] = bf(modelopt_lcg_gauss(&mut rng) * 0.5);
                }
            }
            for h in 0..q_heads {
                for d in 0..hd {
                    q[(t * q_heads + h) * hd + d] = bf(1.0f32 + modelopt_lcg_gauss(&mut rng) * 0.02);
                }
            }
        }
        let cu = vec![0i32, seqlen as i32];
        let ctx = vec![seqlen as i32];
        let q_d = upload(&q);
        let k_d = upload(&k);
        let v_d = upload(&v);
        let g_d = upload(&gate);
        let cu_d = upload(&cu);
        let ctx_d = upload(&ctx);

        let run_prefill = |thresh: f32| -> Vec<u16> {
            err(lib, unsafe { set_skip(thresh) });
            let out_d = upload(&vec![0u16; seqlen * q_heads * hd]);
            err(lib, unsafe {
                prefill_fn(
                    ptr(&q_d), ptr(&k_d), ptr(&v_d), ptr(&g_d), mptr(&out_d),
                    ptr(&cu_d), ptr(&cu_d), std::ptr::null(), 0, 0,
                    std::ptr::null(), std::ptr::null(), 0, 0,
                    1, q_heads as i32, kv_heads as i32, hd as i32, scale, 8.0, 2048, NULL,
                )
            });
            download::<u16>(seqlen * q_heads * hd, &out_d)
        };
        let pre_base = run_prefill(0.0);
        let pre_zero = run_prefill(0.0);
        assert_eq!(pre_base, pre_zero, "A4 prefill threshold=0 must be bit-identical");
        let pre_skip = run_prefill(1e-4);
        let pre_base_f: Vec<f32> = pre_base.iter().copied().map(fb).collect();
        let pre_skip_f: Vec<f32> = pre_skip.iter().copied().map(fb).collect();
        maxerr(&pre_skip_f, &pre_base_f, 1e-3);

        let q_last_d = upload(&q[(seqlen - 1) * q_heads * hd..seqlen * q_heads * hd]);
        let g_last_d = upload(&gate[(seqlen - 1) * q_heads * hd..seqlen * q_heads * hd]);
        let run_decode = |thresh: f32| -> Vec<u16> {
            err(lib, unsafe { set_skip(thresh) });
            let out_d = upload(&vec![0u16; q_heads * hd]);
            err(lib, unsafe {
                decode_fn(
                    ptr(&q_last_d), ptr(&k_d), ptr(&v_d), ptr(&g_last_d), mptr(&out_d),
                    ptr(&ctx_d), std::ptr::null(), 0, 0, std::ptr::null(), std::ptr::null(), 0,
                    1, q_heads as i32, kv_heads as i32, hd as i32, scale, 2048, NULL, 0, NULL,
                )
            });
            download::<u16>(q_heads * hd, &out_d)
        };
        let dec_base = run_decode(0.0);
        let dec_zero = run_decode(0.0);
        assert_eq!(dec_base, dec_zero, "A4 decode threshold=0 must be bit-identical");
        let dec_skip = run_decode(1e-4);
        let dec_base_f: Vec<f32> = dec_base.iter().copied().map(fb).collect();
        let dec_skip_f: Vec<f32> = dec_skip.iter().copied().map(fb).collect();
        maxerr(&dec_skip_f, &dec_base_f, 1e-3);
    }

    #[test]
    fn modelopt_a5_sparse_penalties_match_dense_reference() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_ops";
        init(lib);
        type SparsePenFn = unsafe extern "C" fn(
            *mut f32, *const i32, *const i32, *const i32,
            *const f32, *const f32, *const f32, i32, i32, Stream,
        ) -> i32;
        let run = sym::<SparsePenFn>(lib, "qwen_apply_penalties_sparse");

        let batch = 32usize;
        let vocab = 248_320usize;
        let mut rng = 0xA5_0123_4567u64;
        let mut logits_cpu: Vec<f32> = (0..batch * vocab)
            .map(|i| (((i.wrapping_mul(17) + 11) % 201) as f32 - 100.0) * 0.13)
            .collect();
        let logits_d = upload(&logits_cpu);

        let mut unique_ids = Vec::<i32>::new();
        let mut unique_cnts = Vec::<i32>::new();
        let mut row_offsets = Vec::<i32>::with_capacity(batch + 1);
        let mut pres = vec![0.0f32; batch];
        let mut freq = vec![0.0f32; batch];
        let mut rep = vec![1.0f32; batch];
        row_offsets.push(0);
        for row in 0..batch {
            // Mix empty row, neutral-penalty row, positive/negative penalties, and rep != 1.
            if row == 3 {
                row_offsets.push(unique_ids.len() as i32);
                continue;
            }
            if row != 7 {
                pres[row] = ((row as f32) % 5.0 - 2.0) * 0.25;
                freq[row] = ((row as f32) % 4.0 - 1.0) * 0.15;
                rep[row] = match row % 3 {
                    0 => 1.0,
                    1 => 1.25,
                    _ => 0.85,
                };
            }
            let n_tok = 1 + (row * 13) % 48;
            let mut used = std::collections::HashSet::new();
            for _ in 0..n_tok {
                let tid = ((modelopt_lcg_u01(&mut rng) * (vocab as f32)) as usize).min(vocab - 1) as i32;
                if used.insert(tid) {
                    let cnt = 1 + ((modelopt_lcg_u01(&mut rng) * 9.0) as i32);
                    unique_ids.push(tid);
                    unique_cnts.push(cnt);
                }
            }
            row_offsets.push(unique_ids.len() as i32);
        }

        // Exact CPU dense reference.
        for row in 0..batch {
            let start = row_offsets[row] as usize;
            let end = row_offsets[row + 1] as usize;
            let pr = pres[row];
            let fr = freq[row];
            let rp = rep[row];
            for u in start..end {
                let tid = unique_ids[u] as usize;
                let cnt = unique_cnts[u] as f32;
                let idx = row * vocab + tid;
                let mut v = logits_cpu[idx];
                if rp != 1.0 {
                    v = if v > 0.0 { v / rp } else { v * rp };
                }
                v -= pr + fr * cnt;
                logits_cpu[idx] = v;
            }
        }

        let ids_d = upload(&unique_ids);
        let cnts_d = upload(&unique_cnts);
        let offs_d = upload(&row_offsets);
        let pres_d = upload(&pres);
        let freq_d = upload(&freq);
        let rep_d = upload(&rep);

        err(lib, unsafe {
            run(
                mptr(&logits_d), ptr(&ids_d), ptr(&cnts_d), ptr(&offs_d),
                ptr(&pres_d), ptr(&freq_d), ptr(&rep_d),
                batch as i32, vocab as i32, NULL,
            )
        });
        let got = download::<f32>(batch * vocab, &logits_d);
        for i in 0..got.len() {
            assert_eq!(
                got[i].to_bits(),
                logits_cpu[i].to_bits(),
                "A5 sparse penalty bit mismatch at idx {i}: gpu={} cpu={}",
                got[i],
                logits_cpu[i]
            );
        }
    }

    #[test]
    fn modelopt_b2_nvfp4_4o6_and_mse_sweep_beat_rtn() {
        if !enabled() {
            return;
        }
        let _lock = MODELOPT_GLOBAL_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let lib = "dragha_engine_gemm_moe";
        init(lib);
        type SetModeFn = unsafe extern "C" fn(i32) -> i32;
        type QuantDenseFn = unsafe extern "C" fn(
            *const u16, *mut u8, *mut u8, *mut f32, i32, i32, Stream,
        ) -> i32;
        type DequantDenseFn = unsafe extern "C" fn(
            *const u8, *const u8, *const f32, *mut u16, i32, i32, i32, Stream,
        ) -> i32;
        type QuantMoeFn = unsafe extern "C" fn(
            *const u8, *const f32, *mut u8, *mut u8, *mut f32, i32, i32, i32, i32, Stream,
        ) -> i32;

        let set_mode = sym::<SetModeFn>(lib, "qwen_nvfp4_set_quant_mode");
        let _guard = ModeResetGuard::new(|| {
            let _ = unsafe { set_mode(0) };
        });
        assert_ne!(unsafe { set_mode(-1) }, 0);
        assert_ne!(unsafe { set_mode(3) }, 0);

        let quant_dense = sym::<QuantDenseFn>(lib, "qwen_quantize_bf16_to_nvfp4_dense");
        let dequant_dense = sym::<DequantDenseFn>(lib, "qwen_dequant_nvfp4_dense_to_bf16");
        let quant_moe = sym::<QuantMoeFn>(lib, "qwen_quantize_moe_fp8_to_nvfp4");

        // Part A: Dense BF16 [512, 2048] Gaussian + outlier weight matrix.
        let (n, k) = (512usize, 2048usize);
        let mut rng = 0xB2_1122_3344u64;
        let w_bf16: Vec<u16> = (0..n * k)
            .map(|i| {
                let g = modelopt_lcg_gauss(&mut rng) * 0.4;
                let v = if i % 64 == 7 { g * 6.5 } else { g };
                bf(v)
            })
            .collect();
        let w_f32: Vec<f32> = w_bf16.iter().copied().map(fb).collect();
        let w_d = upload(&w_bf16);

        let eval_dense_mode = |mode: i32| -> f64 {
            err(lib, unsafe { set_mode(mode) });
            let fp4_d = upload(&vec![0u8; n * (k / 2)]);
            let bs_d = upload(&vec![0u8; n * (k / 16)]);
            let gs_d = upload(&vec![0.0f32; n]);
            err(lib, unsafe {
                quant_dense(ptr(&w_d), mptr(&fp4_d), mptr(&bs_d), mptr(&gs_d), n as i32, k as i32, NULL)
            });
            let deq_gpu_d = upload(&vec![0u16; n * k]);
            err(lib, unsafe {
                dequant_dense(ptr(&fp4_d), ptr(&bs_d), ptr(&gs_d), mptr(&deq_gpu_d), 0, n as i32, k as i32, NULL)
            });
            let fp4_h = download::<u8>(n * (k / 2), &fp4_d);
            let bs_h = download::<u8>(n * (k / 16), &bs_d);
            let gs_h = download::<f32>(n, &gs_d);
            let deq_gpu_h: Vec<f32> = download::<u16>(n * k, &deq_gpu_d).into_iter().map(fb).collect();

            let mut sse = 0.0f64;
            for r in 0..n {
                let gs = gs_h[r];
                for c in 0..k {
                    let byte = fp4_h[r * (k / 2) + (c / 2)];
                    let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                    let s_blk = modelopt_e4m3_to_f32(bs_h[r * (k / 16) + (c / 16)]);
                    let qval = modelopt_e2m1_nib_to_f32(nib) * (s_blk * gs);
                    assert!(
                        (deq_gpu_h[r * k + c] - qval).abs() <= 1.0e-2 * qval.abs().max(1.0e-3),
                        "NVFP4QTensor dequant formula mismatch mode={mode} r={r} c={c}: gpu={} ref={}",
                        deq_gpu_h[r * k + c],
                        qval
                    );
                    let diff = (w_f32[r * k + c] as f64) - (qval as f64);
                    sse += diff * diff;
                }
            }
            sse / ((n * k) as f64)
        };

        let mse_rtn = eval_dense_mode(0);
        let mse_4o6 = eval_dense_mode(1);
        let mse_sweep = eval_dense_mode(2);
        assert!(
            mse_sweep <= mse_4o6 && mse_4o6 < mse_rtn,
            "B2 dense NVFP4 MSE ordering violated: sweep={mse_sweep:.6e} 4o6={mse_4o6:.6e} rtn={mse_rtn:.6e}"
        );

        // Part B: MoE FP8 [4, 256, 512] Gaussian + outlier weights with num_halves=2.
        let f32_to_e4m3_signed = |v: f32| -> u8 {
            if v == 0.0 {
                return 0;
            }
            let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
            let c = v.abs().min(448.0);
            if c < 0.015625 {
                let m = ((c * 512.0).round() as i32).clamp(0, 7) as u8;
                return sign | m;
            }
            let mut e = (c.log2().floor() as i32 + 7).clamp(1, 15);
            let step = 2.0f32.powi(e - 7);
            let mut m = ((c / step - 1.0) * 8.0).round() as i32;
            if m >= 8 {
                if e == 15 {
                    m = 6;
                } else {
                    e += 1;
                    m = 0;
                }
            }
            if e == 15 && m >= 7 {
                m = 6;
            }
            sign | ((e as u8) << 3) | ((m as u8) & 7)
        };
        let (ne, mn, mk, nh) = (4usize, 256usize, 512usize, 2usize);
        let mut moe_rng = 0xB2_5566_7788u64;
        let w_fp8: Vec<u8> = (0..ne * mn * mk)
            .map(|i| {
                let g = modelopt_lcg_gauss(&mut moe_rng) * 12.0;
                let v = if i % 64 == 7 { g * 4.0 } else { g };
                f32_to_e4m3_signed(v)
            })
            .collect();
        let w_sf = vec![0.02f32; ne * (mn / 128) * (mk / 128)];
        let w_fp8_d = upload(&w_fp8);
        let w_sf_d = upload(&w_sf);

        let eval_moe_mode = |mode: i32| -> f64 {
            err(lib, unsafe { set_mode(mode) });
            let fp4_d = upload(&vec![0u8; ne * mn * (mk / 2)]);
            let bs_d = upload(&vec![0u8; ne * mn * (mk / 16)]);
            let gs_d = upload(&vec![0.0f32; ne * nh]);
            err(lib, unsafe {
                quant_moe(
                    ptr(&w_fp8_d), ptr(&w_sf_d), mptr(&fp4_d), mptr(&bs_d), mptr(&gs_d),
                    ne as i32, mn as i32, mk as i32, nh as i32, NULL,
                )
            });
            let fp4_h = download::<u8>(ne * mn * (mk / 2), &fp4_d);
            let bs_h = download::<u8>(ne * mn * (mk / 16), &bs_d);
            let gs_h = download::<f32>(ne * nh, &gs_d);
            let half_n = mn / nh;
            let mut sse = 0.0f64;
            for e in 0..ne {
                for r in 0..mn {
                    let gs = gs_h[e * nh + (r / half_n)];
                    for c in 0..mk {
                        let ref_v = modelopt_e4m3_to_f32(w_fp8[(e * mn + r) * mk + c]) * 0.02f32;
                        let byte = fp4_h[(e * mn + r) * (mk / 2) + (c / 2)];
                        let nib = if (c & 1) == 0 { byte & 0xF } else { byte >> 4 };
                        let s_blk = modelopt_e4m3_to_f32(bs_h[(e * mn + r) * (mk / 16) + (c / 16)]);
                        let qv = modelopt_e2m1_nib_to_f32(nib) * s_blk * gs;
                        let d = (ref_v as f64) - (qv as f64);
                        sse += d * d;
                    }
                }
            }
            sse / ((ne * mn * mk) as f64)
        };
        let moe_rtn = eval_moe_mode(0);
        let moe_4o6 = eval_moe_mode(1);
        let moe_sweep = eval_moe_mode(2);
        assert!(
            moe_sweep <= moe_4o6 && moe_4o6 < moe_rtn,
            "B2 MoE NVFP4 MSE ordering violated: sweep={moe_sweep:.6e} 4o6={moe_4o6:.6e} rtn={moe_rtn:.6e}"
        );
    }

    #[test]
    fn modelopt_c4_remap_ids_i32_and_lossless_verify_parity() {
        if !enabled() {
            return;
        }
        let lib = "dragha_engine_ops";
        init(lib);
        type RemapFn = unsafe extern "C" fn(*mut i32, *const i32, i32, Stream) -> i32;
        type VerifyFn = unsafe extern "C" fn(
            *const f32, *const i32, *const i32, *const f32, *const i32,
            *const f32, *const f32, *const i32, *const i32, *const i32,
            *const f32, *const f32,
            *mut i32, *mut i32, *mut i32,
            i32, i32, i32, i32, *mut c_void, usize, Stream,
        ) -> i32;

        let remap_fn = sym::<RemapFn>(lib, "qwen_remap_ids_i32");
        let verify_fn = sym::<VerifyFn>(lib, "qwen_mtp_verify_sample_top_k_top_p");

        // 1. Standalone remap test at full Qwen4 draft/target vocab scale (32768 -> 248320) with -1 sentinels.
        let d2t_big: Vec<i32> = (0..32_768i32).map(|i| (i * 7 + 13) % 248_320).collect();
        let local_ids: Vec<i32> = (0..1024i32)
            .map(|i| if i % 7 == 0 { -1 } else { (i * 31) % 32_768 })
            .collect();
        let d2t_big_d = upload(&d2t_big);
        let ids_d = upload(&local_ids);
        err(lib, unsafe { remap_fn(mptr(&ids_d), ptr(&d2t_big_d), local_ids.len() as i32, NULL) });
        let remapped = download::<i32>(local_ids.len(), &ids_d);
        for (i, (&src, &dst)) in local_ids.iter().zip(remapped.iter()).enumerate() {
            let expected = if src < 0 { src } else { d2t_big[src as usize] };
            assert_eq!(dst, expected, "C4 remap mismatch at idx {i}");
        }

        // 2. End-to-end d2t remap -> full-vocab lossless speculative verify at T=0 and T=0.7.
        let batch = 4usize;
        let num_spec = 2usize;
        let vocab = 2048usize;
        let max_cands = 8usize;
        let d2t: Vec<i32> = (0..256i32).map(|i| i * 5 + 3).collect(); // sparse subset inside [0, 2048)
        let d2t_d = upload(&d2t);

        // Local draft IDs (in 0..256) and candidate lists with -1 padding in step-major [num_spec, batch].
        let draft_local = vec![
            10i32, 5, 7, 15, // step 0 (rows 0..3)
            20, 12, 9, 22,   // step 1 (rows 0..3)
        ];
        let mut cand_ids_local = vec![-1i32; num_spec * batch * max_cands];
        let mut cand_probs = vec![0.0f32; num_spec * batch * max_cands];
        let mut cand_lens = vec![0i32; num_spec * batch];
        for s in 0..num_spec {
            for r in 0..batch {
                let slot = s * batch + r;
                cand_lens[slot] = 4;
                let base = slot * max_cands;
                cand_ids_local[base + 0] = draft_local[slot];
                cand_ids_local[base + 1] = (draft_local[slot] + 1) % 256;
                cand_ids_local[base + 2] = (draft_local[slot] + 2) % 256;
                cand_ids_local[base + 3] = (draft_local[slot] + 3) % 256;
                cand_probs[base + 0] = 0.55;
                cand_probs[base + 1] = 0.25;
                cand_probs[base + 2] = 0.12;
                cand_probs[base + 3] = 0.08;
            }
        }
        let draft_ids_d = upload(&draft_local);
        let cand_ids_d = upload(&cand_ids_local);
        err(lib, unsafe { remap_fn(mptr(&draft_ids_d), ptr(&d2t_d), draft_local.len() as i32, NULL) });
        err(lib, unsafe {
            remap_fn(mptr(&cand_ids_d), ptr(&d2t_d), cand_ids_local.len() as i32, NULL)
        });
        let draft_target = download::<i32>(draft_local.len(), &draft_ids_d);
        let cand_target = download::<i32>(cand_ids_local.len(), &cand_ids_d);
        for (i, &c) in cand_ids_local.iter().enumerate() {
            if c < 0 {
                assert_eq!(cand_target[i], -1);
            } else {
                assert_eq!(cand_target[i], d2t[c as usize]);
            }
        }

        // Build full-vocab target logits [batch * (num_spec + 1), vocab] (batch-major):
        // Row 0: accepts both remapped drafts, bonus is target token 1999 (OUTSIDE d2t!).
        // Row 1: accepts draft 0, rejects draft 1 into target token 1500 (OUTSIDE d2t!).
        // Row 2: rejects draft 0 immediately into target token 1800 (OUTSIDE d2t!).
        // Row 3: stochastic T=0.7 row with peaked target distribution over both in-d2t and out-of-d2t tokens.
        let mut logits = vec![-20.0f32; batch * (num_spec + 1) * vocab];
        let set_peak = |ls: &mut [f32], row: usize, step: usize, tok: usize, val: f32| {
            ls[(row * (num_spec + 1) + step) * vocab + tok] = val;
        };
        // Row 0 (greedy T=0): both accepted + bonus=1999
        set_peak(&mut logits, 0, 0, draft_target[0 * batch + 0] as usize, 10.0);
        set_peak(&mut logits, 0, 1, draft_target[1 * batch + 0] as usize, 10.0);
        set_peak(&mut logits, 0, 2, 1999, 10.0);
        // Row 1 (greedy T=0): accept 0, reject 1 -> 1500
        set_peak(&mut logits, 1, 0, draft_target[0 * batch + 1] as usize, 10.0);
        set_peak(&mut logits, 1, 1, 1500, 10.0);
        // Row 2 (greedy T=0): reject 0 -> 1800
        set_peak(&mut logits, 2, 0, 1800, 10.0);
        // Row 3 (stochastic T=0.7): step 0 has high p_target(draft) => accept; step 1 has 0 mass on draft => reject to 1777 (outside d2t!)
        set_peak(&mut logits, 3, 0, draft_target[0 * batch + 3] as usize, 8.0);
        set_peak(&mut logits, 3, 0, 1600, 1.0);
        set_peak(&mut logits, 3, 1, 1777, 12.0);
        set_peak(&mut logits, 3, 2, 1888, 12.0);

        let temps = vec![0.0f32, 0.0, 0.0, 0.7];
        let top_ps = vec![1.0f32, 1.0, 1.0, 0.95];
        let top_ks = vec![0i32, 0, 0, 32];
        let eos_ids = vec![-1i32; batch];
        let min_rem = vec![0i32; batch];
        let u_accept = vec![0.5f32; batch * num_spec];
        let u_bonus = vec![0.5f32; batch * (num_spec + 1)];

        let logits_d = upload(&logits);
        let cprobs_d = upload(&cand_probs);
        let clens_d = upload(&cand_lens);
        let temps_d = upload(&temps);
        let top_ps_d = upload(&top_ps);
        let top_ks_d = upload(&top_ks);
        let eos_d = upload(&eos_ids);
        let min_d = upload(&min_rem);
        let ua_d = upload(&u_accept);
        let ub_d = upload(&u_bonus);
        let acc_d = upload(&vec![-1i32; batch]);
        let bon_d = upload(&vec![-1i32; batch]);
        let ovf_d = upload(&vec![0i32; 1]);

        err(lib, unsafe {
            verify_fn(
                ptr(&logits_d), ptr(&draft_ids_d), ptr(&cand_ids_d), ptr(&cprobs_d), ptr(&clens_d),
                ptr(&temps_d), ptr(&top_ps_d), ptr(&top_ks_d), ptr(&eos_d), ptr(&min_d),
                ptr(&ua_d), ptr(&ub_d), mptr(&acc_d), mptr(&bon_d), mptr(&ovf_d),
                batch as i32, num_spec as i32, vocab as i32, max_cands as i32, NULL, 0, NULL,
            )
        });
        let acc = download::<i32>(batch, &acc_d);
        let bon = download::<i32>(batch, &bon_d);
        let ovf = download::<i32>(1, &ovf_d);
        assert_eq!(ovf[0], 0, "unexpected overflow in C4 verify");
        assert_eq!(acc, vec![2, 1, 0, 1], "C4 lossless verify accepted_cnt mismatch");
        assert_eq!(bon, vec![1999, 1500, 1800, 1777], "C4 lossless verify bonus_token mismatch");
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn qwen4_cuda_math_requires_cuda_feature() {
    // CPU builds remain total and don't pretend to have validated the device.
}
