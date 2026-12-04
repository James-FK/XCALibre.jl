export TKEBudget

@kwdef struct TKEBudget{V<:AbstractVector,TU,Tp,Tnu,Tnut,VF,SF,TF,ST,FS,FV,G,GP}
    names::V
    # fields of the model being sampled
    U::TU
    p::Tp
    nu::Tnu
    nut::Tnut
    # raw moments, accumulated on every sample
    meanU::VF       # ⟨Uᵢ⟩
    meanUU::ST      # ⟨UᵢUⱼ⟩
    meangradU::TF   # ⟨∂Uᵢ/∂xⱼ⟩
    meanUiUiUj::VF  # ⟨UᵢUᵢUⱼ⟩
    τmean::ST       # ⟨τᵢⱼ⟩
    meanτgradU::SF  # ⟨τᵢⱼ ∂Uᵢ/∂xⱼ⟩
    meanUτ::VF      # ⟨Uᵢτᵢⱼ⟩
    meanLU::VF      # ⟨LUᵢ⟩, L the Laplacian of the momentum equation
    meanULU::SF     # ⟨Uᵢ LUᵢ⟩
    meanE::SF       # ⟨E⟩, E the squared velocity differences across the cell faces (see viscous_face_sums!)
    meangradp::VF   # ⟨∂p/∂xⱼ⟩, the pressure gradient of the momentum equation
    meanUgradp::SF  # ⟨Uⱼ ∂p/∂xⱼ⟩
    # work fields
    k::SF
    kf::FS
    gradk::G
    gradp::GP
    pf::FS
    LU::VF          # LU of one sample, or of ⟨U⟩
    E::SF           # E of one sample, or of ⟨U⟩
    Uface::FV       # velocity across each boundary face (its boundary value, or the periodic partner cell)
    face_coeff::FS  # Laplacian coefficient of each boundary face
    face_share::FS  # share of each boundary face that goes to its cell (1, or ½ if periodic)
    flux::VF
    fluxf::FV
    # budget terms
    convection::SF
    production::SF
    diffusion_pressure::SF
    diffusion_turbulent::SF
    diffusion_viscous::SF
    diffusion_SGS::SF
    dissipation::SF
    dissipation_SGS::SF
    start::Union{Real,Nothing}
    stop::Union{Real,Nothing}
    update_interval::Union{Real,Nothing}
end

"""
    TKEBudget(
    #required arguments
    model;

    #optional keyword arguments
    names::Vector,
    start::Union{Real,Nothing},
    stop::Union{Real,Nothing},
    update_interval::Union{Real,Nothing},
    pressure_gradient=Gauss)

Constructor to allocate memory to store the terms of the turbulent kinetic energy (TKE) budget. Once created, should be passed to the `Configuration` object as an argument with keyword `postprocess`

Every term is a right-hand-side contribution to `∂k/∂t`, with `k = ½⟨u'ᵢu'ᵢ⟩`, so in a statistically steady flow the eight terms sum to zero

| field                 | term                                |
|:----------------------|:------------------------------------|
| `convection`          | `-⟨Uⱼ⟩ ∂k/∂xⱼ`                      |
| `production`          | `-⟨u'ᵢu'ⱼ⟩ ∂⟨Uᵢ⟩/∂xⱼ`               |
| `diffusion_pressure`  | `-⟨u'ⱼ ∂p'/∂xⱼ⟩`                    |
| `diffusion_turbulent` | `-½ ∂⟨u'ᵢu'ᵢu'ⱼ⟩/∂xⱼ`               |
| `diffusion_viscous`   | `ν ∂²k/∂xⱼ∂xⱼ`                      |
| `diffusion_SGS`       | `-∂⟨u'ᵢτ'ᵢⱼ⟩/∂xⱼ`                   |
| `dissipation`         | `-ν⟨∂u'ᵢ/∂xⱼ ∂u'ᵢ/∂xⱼ⟩`             |
| `dissipation_SGS`     | `⟨τ'ᵢⱼ ∂u'ᵢ/∂xⱼ⟩`                   |

where `τᵢⱼ = -2νₜSᵢⱼ` is the modelled (subgrid scale) stress, which is zero for laminar models, and `p` is the kinematic pressure.

The viscous and pressure terms use the solver's own operators, so they hold exactly the energy the solver adds to
or removes from k. (A Gauss gradient spans two cells and misses much of the dissipation of eddies a few cells wide.)
- `dissipation` sums the squared fluctuation differences between next-door cells, as the Laplacian `L` of the
  momentum equation takes them. `diffusion_viscous` is the rest of `ν⟨u'ᵢ Lu'ᵢ⟩`: `ν` times the same Laplacian of
  k, with no flux through a wall.
- `diffusion_pressure` uses the pressure gradient of the momentum equation. It equals `-∂⟨p'u'ⱼ⟩/∂xⱼ` when the
  fluctuations are divergence-free.
Next to a boundary with a time-varying value (`DirichletFunction`), the split between `diffusion_viscous` and
`dissipation` is approximate (the boundary value stands in for its mean); their sum is still exact.

# Input arguments
- `model` the `Physics` object of an incompressible simulation. Its velocity, pressure, viscosity and eddy viscosity fields are sampled.

# Optional arguments
- `names::Vector` the names of the eight output fields, in the order of the table above (which is the default).
- `start::Union{Real,Nothing}` optional keyword which specifies the start of the averaging window, for **steady** simulations, this is in **iterations**, for **transient** simulations it is in **flow time**.
- `stop::Union{Real,Nothing}` optional keyword which specifies the end iteration/time of the averaging window. Default value is the last iteration/timestep.
- `update_interval::Union{Real,Nothing}` optional keyword which specifies how often the statistics are sampled (default value is 1 i.e. every timestep/iteration).
- `pressure_gradient` the gradient scheme of `p`, which must be that of the case (`Schemes(gradient=...)`, default `Gauss`).

Only raw moments are accumulated when sampling. The budget terms are evaluated from them when results are written (`write_interval` in `Runtime`) and on the last iteration, so between writes the term fields hold the values of the last write.
"""
function TKEBudget(model;
    names::Vector = ["convection", "production", "diffusion_pressure", "diffusion_turbulent",
        "diffusion_viscous", "diffusion_SGS", "dissipation", "dissipation_SGS"],
    start::Union{Real,Nothing}=nothing,
    stop::Union{Real,Nothing}=nothing,
    update_interval::Union{Real,Nothing}=nothing,
    pressure_gradient=Gauss)

    length(names) == 8 || throw(ArgumentError("names must hold 8 field names (got $(length(names)))"))
    model.fluid isa AbstractIncompressible || throw(ArgumentError(
        "TKEBudget is only available for incompressible fluids (got $(nameof(typeof(model.fluid))))"))

    mesh = model.domain
    (; U, p) = model.momentum
    nut = model.turbulence isa Laminar ? ConstantScalar(zero(_get_float(mesh))) : model.turbulence.nut

    return TKEBudget(
        names = names,
        U = U,
        p = p,
        nu = model.fluid.nu,
        nut = nut,
        meanU = VectorField(mesh),
        meanUU = SymmetricTensorField(mesh),
        meangradU = TensorField(mesh),
        meanUiUiUj = VectorField(mesh),
        τmean = SymmetricTensorField(mesh),
        meanτgradU = ScalarField(mesh),
        meanUτ = VectorField(mesh),
        meanLU = VectorField(mesh),
        meanULU = ScalarField(mesh),
        meanE = ScalarField(mesh),
        meangradp = VectorField(mesh),
        meanUgradp = ScalarField(mesh),
        k = ScalarField(mesh),
        kf = FaceScalarField(mesh),
        gradk = Grad{Gauss}(ScalarField(mesh)),
        gradp = Grad{pressure_gradient}(p),
        pf = FaceScalarField(mesh),
        LU = VectorField(mesh),
        E = ScalarField(mesh),
        Uface = FaceVectorField(mesh),
        face_coeff = FaceScalarField(mesh),
        face_share = FaceScalarField(mesh),
        flux = VectorField(mesh),
        fluxf = FaceVectorField(mesh),
        convection = ScalarField(mesh),
        production = ScalarField(mesh),
        diffusion_pressure = ScalarField(mesh),
        diffusion_turbulent = ScalarField(mesh),
        diffusion_viscous = ScalarField(mesh),
        diffusion_SGS = ScalarField(mesh),
        dissipation = ScalarField(mesh),
        dissipation_SGS = ScalarField(mesh),
        start = start,
        stop = stop,
        update_interval = update_interval
    )
end

# Mesh-free storage of a SymmetricTensorField (6 unique components), indexed as a 3x3 matrix
struct SymmetricValues{A}
    xx::A
    xy::A
    xz::A
    yy::A
    yz::A
    zz::A
end
Adapt.@adapt_structure SymmetricValues

_symmetric_values(t::SymmetricTensorField) = SymmetricValues(
    t.xx.values, t.xy.values, t.xz.values, t.yy.values, t.yz.values, t.zz.values)

@inline Base.getindex(t::SymmetricValues, i::Integer) = @inbounds SMatrix{3,3}(
    t.xx[i], t.xy[i], t.xz[i],
    t.xy[i], t.yy[i], t.yz[i],
    t.xz[i], t.yz[i], t.zz[i])

# Running mean update m ← m + a(x - m) with a = 1/n, for scalar, vector and tensor storage
@inline _running_mean!(m, i, a, x) = @inbounds m[i] += a*(x - m[i])

@inline function _running_mean!(m::SymmetricValues, i, a, x)
    @inbounds begin
        m.xx[i] += a*(x[1,1] - m.xx[i])
        m.xy[i] += a*(x[1,2] - m.xy[i])
        m.xz[i] += a*(x[1,3] - m.xz[i])
        m.yy[i] += a*(x[2,2] - m.yy[i])
        m.yz[i] += a*(x[2,3] - m.yz[i])
        m.zz[i] += a*(x[3,3] - m.zz[i])
    end
    nothing
end

@inline function _running_mean!(m::TensorValues, i, a, x)
    @inbounds begin
        m.xx[i] += a*(x[1,1] - m.xx[i])
        m.xy[i] += a*(x[1,2] - m.xy[i])
        m.xz[i] += a*(x[1,3] - m.xz[i])
        m.yx[i] += a*(x[2,1] - m.yx[i])
        m.yy[i] += a*(x[2,2] - m.yy[i])
        m.yz[i] += a*(x[2,3] - m.yz[i])
        m.zx[i] += a*(x[3,1] - m.zx[i])
        m.zy[i] += a*(x[3,2] - m.zy[i])
        m.zz[i] += a*(x[3,3] - m.zz[i])
    end
    nothing
end

# Only raw moments are accumulated every sample. Fluctuation statistics are recovered exactly
# from them, e.g. ⟨u'ᵢ Lu'ᵢ⟩ = ⟨Uᵢ LUᵢ⟩ - ⟨Uᵢ⟩⟨LUᵢ⟩, so the budget terms are only evaluated on
# iterations where they are written out (and on the last iteration). Every moment is a cell value,
# so a spanwise (or any) average of the moments gives the budget about that average.
# Every term is written as a right-hand-side contribution to ∂k/∂t, so for a statistically
# steady flow the residual is the sum of all eight terms
# 0 = C + P + Πₚ + Tₜ + Dᵥ + D_SGS + ϵ + ϵ_SGS
function runtime_postprocessing!(tke::TKEBudget, iter::Integer, n_iterations::Integer, S, time, config)
    if must_calculate(tke, iter, n_iterations)
        n = div(iter - tke.start, tke.update_interval) + 1
        accumulate_moments!(tke, S, n, time, config)
    end

    write_interval = config.runtime.write_interval
    writing = iter%write_interval + signbit(write_interval) == 0
    if iter >= tke.start && (writing || iter == n_iterations)
        compute_budget_terms!(tke, time, config)
    end
    return nothing
end

function accumulate_moments!(tke::TKEBudget, S, n, time, config)
    a = one(eltype(tke.meanULU.values))/n
    mesh = tke.k.mesh
    scheme = config.schemes.p.gradient
    tke.gradp isa Grad{scheme} || throw(ArgumentError(
        "the case takes the gradient of p with $scheme: construct TKEBudget with pressure_gradient=$scheme"))

    # what the momentum equation does to the velocity: its Laplacian and its pressure gradient
    sync!(tke.U, mesh, config) # the cells across faces shared with other ranks (no-op serial)
    viscous_face_sums!(tke.LU, tke.E, tke.U, tke, config.boundaries.U, time, config)
    grad!(tke.gradp, tke.pf, tke.p, config.boundaries.p, time, config)
    limit_gradient!(config.schemes.p.limiter, tke.gradp, tke.p, config)

    # Bind values, not fields, so the closure carries no mesh (xcal_foreach runs on any backend)
    U, nut = field_values(tke.U), field_values(tke.nut)
    gradU = field_values(S.gradU.result)
    LU, E, gradp = field_values(tke.LU), field_values(tke.E), field_values(tke.gradp.result)
    meanU, meanUU = field_values(tke.meanU), _symmetric_values(tke.meanUU)
    meangradU = field_values(tke.meangradU)
    meanUiUiUj = field_values(tke.meanUiUiUj)
    τmean, meanτgradU = _symmetric_values(tke.τmean), field_values(tke.meanτgradU)
    meanUτ = field_values(tke.meanUτ)
    meanLU, meanULU, meanE = field_values(tke.meanLU), field_values(tke.meanULU), field_values(tke.meanE)
    meangradp, meanUgradp = field_values(tke.meangradp), field_values(tke.meanUgradp)

    xcal_foreach(meanULU, config) do i
        @inbounds begin
            Ui = U[i]
            G = gradU[i]
            τ = -nut[i]*(G + G') # modelled stress τᵢⱼ = -2νₜSᵢⱼ
            LUi = LU[i]
            gp = gradp[i]

            _running_mean!(meanU, i, a, Ui)
            _running_mean!(meanUU, i, a, Ui*Ui')
            _running_mean!(meangradU, i, a, G)
            _running_mean!(meanUiUiUj, i, a, (Ui⋅Ui)*Ui)
            _running_mean!(τmean, i, a, τ)
            _running_mean!(meanτgradU, i, a, τ⋅G)
            _running_mean!(meanUτ, i, a, τ*Ui) # τ is symmetric: Uᵢτᵢⱼ = τⱼᵢUᵢ
            _running_mean!(meanLU, i, a, LUi)
            _running_mean!(meanULU, i, a, Ui⋅LUi)
            _running_mean!(meanE, i, a, E[i])
            _running_mean!(meangradp, i, a, gp)
            _running_mean!(meanUgradp, i, a, Ui⋅gp)
        end
    end
    return nothing
end

function compute_budget_terms!(tke::TKEBudget, time, config)
    mesh = tke.k.mesh
    UBCs = config.boundaries.U
    (; backend) = config.hardware
    (; flux) = tke

    # E of the mean velocity, for the dissipation (the L⟨U⟩ it also gives is not needed: it equals ⟨LU⟩)
    sync!(tke.meanU, mesh, config) # the cells across faces shared with other ranks (no-op serial)
    viscous_face_sums!(tke.LU, tke.E, tke.meanU, tke, UBCs, time, config)

    nu = field_values(tke.nu)
    meanU, meanUU = field_values(tke.meanU), _symmetric_values(tke.meanUU)
    meangradU = field_values(tke.meangradU)
    meanUiUiUj = field_values(tke.meanUiUiUj)
    τmean, meanτgradU = _symmetric_values(tke.τmean), field_values(tke.meanτgradU)
    meanUτ = field_values(tke.meanUτ)
    meanLU, meanULU, meanE = field_values(tke.meanLU), field_values(tke.meanULU), field_values(tke.meanE)
    meangradp, meanUgradp = field_values(tke.meangradp), field_values(tke.meanUgradp)
    E_meanU = field_values(tke.E) # E of ⟨U⟩, not to be confused with meanE = ⟨E⟩
    k, fluxv = field_values(tke.k), field_values(flux)
    production, dissipation = field_values(tke.production), field_values(tke.dissipation)
    dissipation_SGS = field_values(tke.dissipation_SGS)
    diffusion_pressure, diffusion_viscous = field_values(tke.diffusion_pressure), field_values(tke.diffusion_viscous)

    ###### Terms without spatial derivatives of the statistics ######

    xcal_foreach(k, config) do i
        @inbounds begin
            Um = meanU[i]
            G = meangradU[i]
            R = meanUU[i] - Um*Um' # Reynolds stress Rᵢⱼ = ⟨UᵢUⱼ⟩ - ⟨Uᵢ⟩⟨Uⱼ⟩

            # Production = -⟨u'ᵢu'ⱼ⟩ ∂⟨Uᵢ⟩/∂xⱼ
            production[i] = -(R⋅G)

            # Dissipation = -ν (⟨E⟩ - E(⟨U⟩)): the squared fluctuation differences across the faces
            dissipation[i] = -nu[i]*(meanE[i] - E_meanU[i])

            # Viscous diffusion: what the viscous term does to k, ν⟨u'ᵢ Lu'ᵢ⟩, less the dissipation
            diffusion_viscous[i] = nu[i]*(meanULU[i] - Um⋅meanLU[i]) - dissipation[i]

            # Pressure = -⟨u'ⱼ ∂p'/∂xⱼ⟩ = -(⟨Uⱼ ∂p/∂xⱼ⟩ - ⟨Uⱼ⟩⟨∂p/∂xⱼ⟩)
            diffusion_pressure[i] = -(meanUgradp[i] - Um⋅meangradp[i])

            # ϵ_SGS = ⟨τ'ᵢⱼ ∂u'ᵢ/∂xⱼ⟩ = ⟨τᵢⱼ ∂Uᵢ/∂xⱼ⟩ - ⟨τᵢⱼ⟩⟨∂Uᵢ/∂xⱼ⟩ (a sink, like the viscous dissipation)
            dissipation_SGS[i] = meanτgradU[i] - τmean[i]⋅G

            k[i] = tr(R)/2
        end
    end

    ###### Diffusion terms: divergence of a flux of fluctuation correlations ######

    ## Diffusion due to fluctuations = -½ ∂⟨u'ᵢu'ᵢu'ⱼ⟩/∂xⱼ ##
    # ⟨u'ᵢu'ᵢu'ⱼ⟩ = ⟨UᵢUᵢUⱼ⟩ - ⟨Uⱼ⟩⟨UᵢUᵢ⟩ - 2⟨Uᵢ⟩⟨UᵢUⱼ⟩ + 2⟨Uᵢ⟩⟨Uᵢ⟩⟨Uⱼ⟩
    xcal_foreach(k, config) do i
        @inbounds begin
            Um = meanU[i]
            UU = meanUU[i]
            fluxv[i] = meanUiUiUj[i] - tr(UU)*Um - 2*(UU*Um) + 2*(Um⋅Um)*Um
        end
    end
    fluctuation_divergence!(tke.diffusion_turbulent, tke, -1/2, UBCs, time, config)

    ## Subgrid scale diffusion = -∂⟨u'ᵢτ'ᵢⱼ⟩/∂xⱼ, with ⟨u'ᵢτ'ᵢⱼ⟩ = ⟨Uᵢτᵢⱼ⟩ - ⟨Uᵢ⟩⟨τᵢⱼ⟩ ##
    xcal_foreach(k, config) do i
        @inbounds fluxv[i] = meanUτ[i] - τmean[i]*meanU[i]
    end
    fluctuation_divergence!(tke.diffusion_SGS, tke, -1, UBCs, time, config)

    ###### Convection = -⟨Uⱼ⟩∂k/∂xⱼ ######

    periodicBCs = filter(BC -> BC isa Union{Periodic,PeriodicParent}, UBCs)
    walls = [BC.IDs_range for BC ∈ UBCs if BC isa Wall && !isempty(BC.IDs_range)]

    # ∇k from face values: k = 0 on walls, zero gradient on every other (non-periodic) boundary
    sync!(tke.k, mesh, config) # no-op serial
    interpolate!(tke.kf, tke.k, config)
    isempty(periodicBCs) || correct_boundaries!(tke.kf, tke.k, periodicBCs, time, config)
    foreach(IDs_range -> wall_correction!(tke.kf, IDs_range, config), walls)
    green_gauss!(tke.gradk, tke.kf, config)
    gradkv = field_values(tke.gradk.result)
    convection = field_values(tke.convection)
    xcal_foreach(k, config) do i
        @inbounds convection[i] = -(meanU[i]⋅gradkv[i])
    end

    KernelAbstractions.synchronize(backend)
    return nothing
end

# The two face sums of each cell, for a cell velocity field W (one sample of U, or ⟨U⟩):
#   LW = (1/V) Σ_f g_f ΔW_f           the Laplacian of the momentum equation
#   E  = (1/V) Σ_f s_f g_f |ΔW_f|²
# ΔW_f is W across face f (the next-door cell, the periodic partner or the boundary value) minus W of the cell,
# g_f the face coefficient of the momentum Laplacian (area/distance), and s_f the share of face f that goes to
# this cell: ½ when another cell shares the face (a periodic partner too), 1 for any other boundary face.
# Then W·LW = L(|W|²/2) - E exactly: E gives the dissipation, the rest of W·LW the viscous diffusion.
function viscous_face_sums!(LW, E, W, tke, UBCs, time, config)
    mesh = W.mesh
    (; cells, cell_faces, cell_neighbours, face_gDiff, boundary_cellsID) = mesh
    (; boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    Wv, LWv, Ev = field_values(W), field_values(LW), field_values(E)
    Uface, coeff, share = field_values(tke.Uface), field_values(tke.face_coeff), field_values(tke.face_share)

    # W across each boundary face: its boundary value, or the partner cell of a periodic face
    interpolate!(tke.Uface, W, config)
    correct_boundaries!(tke.Uface, W, UBCs, time, config)
    xcal_foreach(boundary_cellsID, config) do f
        @inbounds begin
            coeff[f] = face_gDiff[f]
            share[f] = one(eltype(share))
        end
    end
    for BC ∈ UBCs
        BC isa Union{Periodic,PeriodicParent} && periodic_faces!(BC, tke, W, mesh, config)
    end

    # internal faces: one work item per cell, over its faces
    xcal_foreach(Ev, config) do i
        @inbounds begin
            Wi = Wv[i]
            lw, e = zero(Wi), zero(eltype(Ev))
            for fi ∈ cells.faces_range[i]
                g = face_gDiff[cell_faces[fi]]
                d = Wv[cell_neighbours[fi]] - Wi
                lw += g*d
                e += g*(d⋅d)/2
            end
            LWv[i] = lw/cells.volume[i]
            Ev[i] = e/cells.volume[i]
        end
    end

    # boundary faces: one work item per boundary cell, over its boundary faces
    xcal_foreach(boundary_cells, config) do j
        @inbounds begin
            cID = boundary_cells[j]
            Wc = Wv[cID]
            lw, e = zero(Wc), zero(eltype(Ev))
            for m ∈ boundary_cell_faces_range[j]
                f = boundary_cell_faces[m]
                d = Uface[f] - Wc
                lw += coeff[f]*d
                e += share[f]*coeff[f]*(d⋅d)
            end
            LWv[cID] += lw/cells.volume[cID]
            Ev[cID] += e/cells.volume[cID]
        end
    end
    return nothing
end

# A periodic face: W across it is the partner cell, its coefficient is the one the momentum Laplacian takes
# (Laplacian{Linear} of Periodic, from the parent face), and each side keeps half of it, as of an internal face
function periodic_faces!(BC, tke, W, mesh, config)
    (; IDs_range) = BC
    isempty(IDs_range) && return nothing
    (; cells, faces, boundary_cellsID) = mesh
    (; face_map, transform) = BC.value
    distance = transform.distance
    isparent = BC isa PeriodicParent
    Wv = field_values(W)
    Uface, coeff, share = field_values(tke.Uface), field_values(tke.face_coeff), field_values(tke.face_share)
    xcal_foreach(face_map, config) do i # face_map has one entry per face of the patch
        @inbounds begin
            fID = IDs_range[i]
            cell, partner = boundary_cellsID[fID], faces.ownerCells[face_map[i]][1]
            fP, cP, cC = isparent ? (fID, cell, partner) : (face_map[i], partner, cell)
            area, normal, e = faces.area[fP], faces.normal[fP], faces.e[fP]
            Δ = norm((cells.centre[cC] - distance) - cells.centre[cP])
            Sf = area*normal
            coeff[fID] = norm(((Sf⋅Sf)/(Sf⋅e))*e)/Δ
            share[fID] = one(eltype(share))/2
            Uface[fID] = Wv[partner]
        end
    end
    return nothing
end

# out = scale ∇⋅flux for the cell flux of fluctuation correlations held in tke.flux
function fluctuation_divergence!(out, tke::TKEBudget, scale, UBCs, time, config)
    (; flux, fluxf) = tke
    # ghost values feed the faces shared with other ranks: the SGS flux depends on gradU, whose
    # ghost values are not exchanged (no-op serial)
    sync!(flux, flux.mesh, config)
    interpolate!(fluxf, flux, config)
    fluctuation_boundaries!(fluxf, flux, UBCs, time, config)
    div!(out, fluxf, config)
    out.values .*= eltype(out.values)(scale)
    return nothing
end

# Face BCs for fluctuation correlations such as ⟨u'ᵢτ'ᵢⱼ⟩: the U BCs cannot be reused directly
# because a Dirichlet U sets the face value to U itself. Fixed-value U means u' = 0 on that face,
# so the correlation is zero; a time-varying inlet (DirichletFunction) falls back to zero gradient.
function fluctuation_boundaries!(psif::FaceVectorField, psi::VectorField, UBCs, time, config)
    correct_boundaries!(psif, psi, UBCs, time, config) # handles periodic, symmetry and outlets
    for BC ∈ UBCs
        fluctuation_boundary!(BC, psif, psi, config)
    end
    return nothing
end

fluctuation_boundary!(BC, psif, psi, config) = nothing

fluctuation_boundary!(BC::Union{Dirichlet,Wall,RotatingWall}, psif, psi, config) = begin
    (; IDs_range) = BC
    isempty(IDs_range) && return nothing
    (; backend, workgroup) = config.hardware
    kernel! = _sized(_zero_patch!, backend, workgroup, length(IDs_range))
    kernel!(psif.x.values, psif.y.values, psif.z.values, IDs_range)
    nothing
end

fluctuation_boundary!(BC::DirichletFunction, psif, psi, config) = begin
    (; IDs_range) = BC
    isempty(IDs_range) && return nothing
    (; backend, workgroup) = config.hardware
    kernel! = _sized(_zero_gradient_patch!, backend, workgroup, length(IDs_range))
    kernel!(psif.x.values, psif.y.values, psif.z.values, field_values(psi), IDs_range,
        psif.mesh.boundary_cellsID)
    nothing
end

@kernel inbounds=true function _zero_patch!(x, y, z, IDs_range)
    i = @index(Global)
    fID = IDs_range[i]
    x[fID] = zero(eltype(x))
    y[fID] = zero(eltype(y))
    z[fID] = zero(eltype(z))
end

@kernel inbounds=true function _zero_gradient_patch!(x, y, z, psi, IDs_range, boundary_cellsID)
    i = @index(Global)
    fID = IDs_range[i]
    psic = psi[boundary_cellsID[fID]]
    x[fID] = psic[1]
    y[fID] = psic[2]
    z[fID] = psic[3]
end

# k = 0 on the faces of a wall patch
wall_correction!(kf::FaceScalarField, IDs_range::UnitRange, config) = begin
    (; backend, workgroup) = config.hardware
    kernel! = _sized(_wall_correction!, backend, workgroup, length(IDs_range))
    kernel!(kf.values, IDs_range)
    nothing
end

@kernel inbounds=true function _wall_correction!(kf, IDs_range)
    i = @index(Global)
    kf[IDs_range[i]] = zero(eltype(kf))
end

function convert_time_to_iterations(tke::TKEBudget, model, dt, iterations)

    if model.time === Transient()

        if tke.start === nothing
            start = 1
        else
            tke.start >= 0 || throw(ArgumentError("Start must be ≥ 0 (got $(tke.start))"))
            start = clamp(ceil(Int, tke.start / dt), 1, iterations)
        end

        if tke.stop === nothing
            stop = iterations
        else
            tke.stop >= 0 || throw(ArgumentError("Stop must be ≥ 0 (got $(tke.stop))"))
            stop = clamp(floor(Int, tke.stop / dt), 1, iterations)
        end

        if tke.update_interval === nothing
            update_interval = 1
        else
            tke.update_interval > 0 || throw(ArgumentError("update_interval must be > 0 (got $(tke.update_interval))"))
            update_interval = max(1, floor(Int, tke.update_interval / dt))
        end

        stop >= start || throw(ArgumentError("After conversion with dt=$dt the averaging window is empty (start=$start, stop=$stop)"))

    else  # steady

        if tke.start === nothing
            start = 1
        else
            tke.start isa Integer || throw(ArgumentError("For steady runs, start must be an integer (got $(tke.start))"))
            tke.start >= 1 || throw(ArgumentError("Start must be ≥ 1 (got $(tke.start))"))
            start = tke.start
        end

        if tke.stop === nothing
            stop = iterations
        else
            tke.stop isa Integer || throw(ArgumentError("For steady runs, stop must be an integer (got $(tke.stop))"))
            tke.stop >= 1 || throw(ArgumentError("Stop must be ≥ 1 (got $(tke.stop))"))
            stop = tke.stop
        end

        if tke.update_interval === nothing
            update_interval = 1
        else
            tke.update_interval isa Integer || throw(ArgumentError("For steady runs, update_interval must be an integer (got $(tke.update_interval))"))
            tke.update_interval >= 1 || throw(ArgumentError("update_interval must be ≥ 1 (got $(tke.update_interval))"))
            update_interval = tke.update_interval
        end

        stop >= start || throw(ArgumentError("stop must be ≥ start (got start=$start, stop=$stop)"))
        stop <= iterations || throw(ArgumentError("stop ($stop) must be ≤ iterations ($iterations)"))
    end

    # copy every field across, replacing only the converted averaging window
    fields = fieldnames(TKEBudget)
    kwargs = merge(NamedTuple{fields}(getfield.(Ref(tke), fields)),
        (start = start, stop = stop, update_interval = update_interval))
    return TKEBudget(; kwargs...)
end
