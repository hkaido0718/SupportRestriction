# R reference values for the Andrews-Soares test in as_test.py.
#
# Run from this directory:
#
#     Rscript make_reference.R
#
# It writes three files next to this script:
#
#   synthetic_data.csv   the 16 fictional observations (y, d)
#   synthetic_draws.csv  10,000 x 2 standard normal draws from set.seed(123)
#   r_reference.csv      what AS_test returns for the cases compared with Python
#
# The Python side (run_synthetic.py and tests/test_as_test.py) reads the same three
# files, so nothing there needs R.

## ---- AS_test, copied verbatim from app_spillover_covariance.R ------------------------
  AS_test <- function(alpha, m_bar, n, Sigma, Z){
    
    if (length(Sigma) == 1) {
      # 1-dimensional case (scalar Sigma)
      sd_val <- sqrt(max(Sigma, 1e-12))  # regularize for safety
      T_stat <- max(sqrt(n) * m_bar / sd_val, 0)
      
      Z_scaled <- Z * sd_val  # Z is assumed to be (n_sim x 1)
      c_hat <- quantile(apply(Z_scaled, 1, max), 1 - alpha)
      res <- as.numeric(T_stat > c_hat)
      
      return(list(
        reject = res,
        T_stat = T_stat,
        c_hat = c_hat
      ))
    }
    
    # computing test statistic
    variances <- diag(Sigma)
    if (any(!is.finite(variances)) || any(variances <= 0)) {
      stop("A moment has zero or invalid estimated variance; review this case.")
    }
    
    D_inv <- diag(1 / sqrt(variances))
    Omega <- D_inv %*% Sigma %*% D_inv
    Omega <- (Omega + t(Omega)) / 2
    
    Eigen <- eigen(Omega, symmetric = TRUE)
    tol <- 1e-10 * max(1, max(abs(Eigen$values)))
    
    if (min(Eigen$values) < -tol) {
      stop("Estimated correlation matrix is not positive semidefinite.")
    }
    
    Omega_half <- Eigen$vectors %*%
      diag(sqrt(pmax(Eigen$values, 0))) %*%
      t(Eigen$vectors)
    
    T_stat <-  max( max( sqrt(n) * as.numeric( D_inv %*% m_bar ) ), 0)
    
    # moment selection
    I_hat <- which( sqrt(n) * as.numeric( D_inv %*% m_bar ) > -log(n)  ) 
    
    if(length(I_hat) == 0){
      # if all very negative, do not reject
      res <- 0
      c_hat <- NA_real_
      # to return a p-value
      # res <- 1
    } else {
      # otherwise compute the critical value
      Z_hat <- as.matrix( (Z %*% Omega_half)[, I_hat] ) # Note: allowing for positive semi-definite Omega
      
      # option to return a p-value
      #p_val <- mean( sapply(1:nrow(Z_hat), FUN = function(r) max(Z_hat[r,])  >= T_stat ) )
      # res <- p_val
      
      # test
      c_hat <- quantile( sapply(1:nrow(Z_hat), FUN = function(r) max(Z_hat[r,]) ), 1-alpha)
      res <- as.numeric( 1*(T_stat > c_hat) )
    }
    
    return(list(
      reject = res,
      T_stat = T_stat,
      c_hat = c_hat
    ))
  }
## ---- end of the verbatim copy ---------------------------------------------------------

# AS_test returns the decision, the statistic and the critical value. The simulated
# maxima behind the critical value, needed for K and the p-value, are recomputed here
# with the same statements as inside the function (general branch).
as_maxima <- function(m_bar, n, Sigma, Z) {
  D_inv <- diag(1 / sqrt(diag(Sigma)))
  Omega <- D_inv %*% Sigma %*% D_inv
  Omega <- (Omega + t(Omega)) / 2
  Eigen <- eigen(Omega, symmetric = TRUE)
  Omega_half <- Eigen$vectors %*%
    diag(sqrt(pmax(Eigen$values, 0))) %*%
    t(Eigen$vectors)
  I_hat <- which(sqrt(n) * as.numeric(D_inv %*% m_bar) > -log(n))
  Z_hat <- as.matrix((Z %*% Omega_half)[, I_hat])
  list(
    maxima = sapply(1:nrow(Z_hat), FUN = function(r) max(Z_hat[r, ])),
    selected = I_hat
  )
}

reference <- list()
record <- function(case, fit, K = NA, B = NA, selected = NA) {
  reference[[length(reference) + 1]] <<- data.frame(
    case = case,
    statistic = sprintf("%.17g", fit$T_stat),
    critical_value = sprintf("%.17g", fit$c_hat),
    reject = as.integer(fit$reject),
    K = K,
    n_draws = B,
    p_value = if (is.na(K)) NA else sprintf("%.15g", K / B),
    selected_rows_1based = if (all(is.na(selected))) NA else paste(selected, collapse = " ")
  )
}

## ---- Shared inputs (assignment, Section 5, step 1) -----------------------------------
dat <- data.frame(
  y = rep(c(0, 1, 0, 1), times = c(6, 2, 2, 6)),
  d = rep(0:1, each = 8)
)
set.seed(123)
draws <- matrix(rnorm(10000 * 2), ncol = 2)
write.csv(dat, "synthetic_data.csv", row.names = FALSE)
write.csv(draws, "synthetic_draws.csv", row.names = FALSE)

# write.csv keeps 15 significant digits, so the file differs from `draws` in the last
# digits. Python reads the file; the reference values therefore use the file as well.
draws_csv <- unname(as.matrix(read.csv("synthetic_draws.csv")))

## ---- Moments of the synthetic cross-section (Section 5, step 2) ----------------------
q <- c(mean(dat$y[dat$d == 0]), mean(dat$y[dat$d == 1]))
n_d <- c(sum(dat$d == 0), sum(dat$d == 1))
n <- nrow(dat)
m <- c(q[1] - q[2], q[2] - q[1])
v <- n * sum(q * (1 - q) / n_d)
Sigma <- v * matrix(c(1, -1, -1, 1), nrow = 2)

## ---- Case "section5": 10,000 shared draws ---------------------------------------------
# The correlation is -1, so the simulated maximum is |draws_b1 - draws_b2| / sqrt(2).
fit <- AS_test(alpha = 0.05, m_bar = m, n = n, Sigma = Sigma, Z = draws_csv)
maxima <- abs(draws_csv[, 1] - draws_csv[, 2]) / sqrt(2)
K <- sum(maxima >= fit$T_stat)
general <- as_maxima(m, n, Sigma, draws_csv)
stopifnot(K == sum(general$maxima >= fit$T_stat), length(general$selected) == 2)
record("section5", fit, K, nrow(draws_csv), general$selected)

# The same with the draws as generated (the assignment's code, without the file).
fit_memory <- AS_test(alpha = 0.05, m_bar = m, n = n, Sigma = Sigma, Z = draws)
K_memory <- sum(abs(draws[, 1] - draws[, 2]) / sqrt(2) >= fit_memory$T_stat)
stopifnot(
  fit_memory$reject == fit$reject,
  K_memory == K,
  fit_memory$T_stat == fit$T_stat,
  abs(fit_memory$c_hat - fit$c_hat) < 1e-12
)
record("section5_draws_in_memory", fit_memory, K_memory, nrow(draws), general$selected)

## ---- Case "section4": the five fixed draws --------------------------------------------
Z5 <- rbind(c(0, 0), c(1, 0), c(1, -1), c(2, -1), c(2, -2))
fit5 <- AS_test(alpha = 0.05, m_bar = m, n = n, Sigma = Sigma, Z = Z5)
K5 <- sum(abs(Z5[, 1] - Z5[, 2]) / sqrt(2) >= fit5$T_stat)
record("section4", fit5, K5, nrow(Z5), as_maxima(m, n, Sigma, Z5)$selected)

## ---- Case "three_inequalities" (not in the assignment) --------------------------------
# In the cases above the two rows are exchangeable: swapping them, or the two draw
# columns, changes nothing. This case has unequal correlations and one row below the
# selection threshold, so it detects a mix-up of rows or columns. The third draw column
# is the first column of the shared file in reverse order. run_synthetic.py and the
# tests hard-code the same m3, Sigma3 and n3.
m3 <- c(0.15, -0.9, 0.02)
Sigma3 <- matrix(c( 1.0, 0.5, -0.2,
                    0.5, 2.0,  0.3,
                   -0.2, 0.3,  0.5), nrow = 3, byrow = TRUE)
n3 <- 100
Z3 <- cbind(draws_csv, rev(draws_csv[, 1]))
fit3 <- AS_test(alpha = 0.05, m_bar = m3, n = n3, Sigma = Sigma3, Z = Z3)
general3 <- as_maxima(m3, n3, Sigma3, Z3)
K3 <- sum(general3$maxima >= fit3$T_stat)
stopifnot(identical(as.integer(general3$selected), c(1L, 3L)))
stopifnot(abs(quantile(general3$maxima, 0.95) - fit3$c_hat) < 1e-12)
record("three_inequalities", fit3, K3, nrow(Z3), general3$selected)

## ---- Case "scalar_branch": one inequality (J = 1) with s_1 = 2 ------------------------
# With a scalar Sigma, AS_test takes a separate branch: it multiplies the draws by
# s_1 = sqrt(Sigma), although the statistic is studentized. as_test.py uses the
# studentized algorithm for J = 1 too, so its critical value is c_hat / s_1.
Z1 <- draws_csv[, 1, drop = FALSE]
fit1 <- AS_test(alpha = 0.05, m_bar = 0.2, n = 100, Sigma = 4, Z = Z1)
record("scalar_branch", fit1)

## ---- Write and show -------------------------------------------------------------------
reference <- do.call(rbind, reference)
reference$r_version <- R.version.string
write.csv(reference, "r_reference.csv", row.names = FALSE, quote = FALSE, na = "")
print(reference, row.names = FALSE)
